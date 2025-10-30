from typing import Any, List, Tuple, Dict, Sequence, Optional
import math
from dataclasses import dataclass
from pydantic import BaseModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.trm.embeddings import CastedEmbedding, CastedSparseEmbedding, RotaryEmbedding
from models.trm.layers import CastedLinear, Attention, SwiGLU, rms_norm, CosSin
from models.trm.trm_utils import trunc_normal_init_, IGNORE_LABEL_ID


@dataclass
class TinyRecursionModelInnerCarry:
    z_H: torch.Tensor
    z_L: torch.Tensor


@dataclass
class TinyRecursionModelCarry:
    inner_carry: TinyRecursionModelInnerCarry
    steps: torch.Tensor
    halted: torch.Tensor
    current_data: Dict[str, torch.Tensor]


class TinyRecursionModelConfig(BaseModel):
    batch_size: int
    seq_len: int
    puzzle_emb_ndim: int = 0
    num_puzzle_identifiers: int
    vocab_size: int

    H_cycles: int
    L_cycles: int

    num_layers: int

    # Transformer config
    hidden_size: int
    expansion: float
    num_heads: int
    pos_encodings: str

    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    # Halting Q-learning config
    halt_max_steps: int
    halt_exploration_prob: float

    forward_dtype: str = "bfloat16"

    # Alexia: added
    mlp_t: bool = False  # use mlp on L instead of transformer
    puzzle_emb_len: int = 0  # if non-zero, its specified to this value
    no_ACT_continue: bool = True  # No continue ACT loss, only use the sigmoid of the halt which makes much more sense


class TinyRecursionBlock(nn.Module):
    def __init__(self, config: TinyRecursionModelConfig):
        super(TinyRecursionBlock, self).__init__()

        self.config = config
        if self.config.mlp_t:
            if self.config.puzzle_emb_len == 0:
                self.puzzle_emb_len = -(self.config.puzzle_emb_ndim // -self.config.hidden_size)
            else:
                self.puzzle_emb_len = self.config.puzzle_emb_len
            self.mlp_t = SwiGLU(
                hidden_size=self.config.seq_len + self.puzzle_emb_len, # L
                expansion=config.expansion,
            )
        else:
            self.self_attn = Attention(
                hidden_size=config.hidden_size,
                head_dim=config.hidden_size // config.num_heads,
                num_heads=config.num_heads,
                num_key_value_heads=config.num_heads,
                causal=False
            )
        self.mlp = SwiGLU(
            hidden_size=config.hidden_size,
            expansion=config.expansion,
        )
        self.norm_eps = config.rms_norm_eps

    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor) -> torch.Tensor:
        # B, L, D = hidden_states.shape
        # Post Norm
        if self.config.mlp_t:
            hidden_states = hidden_states.transpose(1, 2)
            out = self.mlp_t(hidden_states)
            hidden_states = rms_norm(hidden_states + out, variance_epsilon=self.norm_eps)
            hidden_states = hidden_states.transpose(1, 2)
        else:
            # Self Attention
            hidden_states = rms_norm(hidden_states + self.self_attn(cos_sin=cos_sin, hidden_states=hidden_states), variance_epsilon=self.norm_eps)
        # Fully Connected
        out = self.mlp(hidden_states)
        hidden_states = rms_norm(hidden_states + out, variance_epsilon=self.norm_eps)
        return hidden_states


class TinyRecursionModule(nn.Module):
    def __init__(self, blocks: List[TinyRecursionBlock]):
        super(TinyRecursionModule, self).__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, hidden_states: torch.Tensor, input_injection: torch.Tensor, **kwargs) -> torch.Tensor:
        hidden_states = hidden_states + input_injection

        for block in self.blocks:
            hidden_states = block(hidden_states=hidden_states, **kwargs)

        return hidden_states


class TinyRecursionModelInner(nn.Module):
    def __init__(self, config: TinyRecursionModelConfig):
        super(TinyRecursionModelInner, self).__init__()

        self.config = config
        self.forward_dtype = getattr(torch, self.config.forward_dtype)

        # I/O
        self.embed_scale = math.sqrt(self.config.hidden_size)
        embed_init_std = 1.0 / self.embed_scale

        self.embed_tokens = CastedEmbedding(self.config.vocab_size,
                                            self.config.hidden_size,
                                            init_std=embed_init_std,
                                            cast_to=self.forward_dtype)
        # Two separate output heads for dual arithmetic results
        self.lm_head_1 = CastedLinear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.lm_head_2 = CastedLinear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.q_head = CastedLinear(self.config.hidden_size, 2, bias=True)

        if self.config.puzzle_emb_len == 0:
            self.puzzle_emb_len = -(self.config.puzzle_emb_ndim // -self.config.hidden_size)
        else:
            self.puzzle_emb_len = self.config.puzzle_emb_len  # ceil div

        if self.config.puzzle_emb_ndim > 0:
            # Zero init puzzle embeddings
            self.puzzle_emb = CastedSparseEmbedding(self.config.num_puzzle_identifiers,
                                                    self.config.puzzle_emb_ndim,
                                                    batch_size=self.config.batch_size,
                                                    init_std=0,
                                                    cast_to=self.forward_dtype)

        # LM Blocks
        if self.config.pos_encodings == "rope":
            self.rotary_emb = RotaryEmbedding(dim=self.config.hidden_size // self.config.num_heads,
                                              max_position_embeddings=self.config.seq_len + self.puzzle_emb_len,
                                              base=self.config.rope_theta)
        elif self.config.pos_encodings == "learned":
            self.embed_pos = CastedEmbedding(self.config.seq_len + self.puzzle_emb_len,
                                             self.config.hidden_size,
                                             init_std=embed_init_std,
                                             cast_to=self.forward_dtype)

        self.L_level = TinyRecursionModule(
            blocks=[TinyRecursionBlock(self.config) for _i in range(self.config.num_layers)])

        # Initial states
        self.H_init = nn.Buffer(trunc_normal_init_(torch.empty(self.config.hidden_size, dtype=self.forward_dtype), std=1), persistent=True)
        self.L_init = nn.Buffer(trunc_normal_init_(torch.empty(self.config.hidden_size, dtype=self.forward_dtype), std=1), persistent=True)

        # Q head special init
        # Init Q to (almost) zero for faster learning during bootstrapping
        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)  # type: ignore

    def _input_embeddings(self, inputs: torch.Tensor, puzzle_identifiers: torch.Tensor):
        embedding = self.embed_tokens(inputs.to(torch.int32))

        # Puzzle embeddings (only used for ARC)
        if self.config.puzzle_emb_ndim > 0:
            puzzle_embedding = self.puzzle_emb(puzzle_identifiers)
            pad_count = self.puzzle_emb_len * self.config.hidden_size - puzzle_embedding.shape[-1]
            if pad_count > 0:
                puzzle_embedding = F.pad(puzzle_embedding, (0, pad_count))

            embedding = torch.cat((puzzle_embedding.view(-1, self.puzzle_emb_len, self.config.hidden_size), embedding),
                                  dim=-2)

        # Position embeddings
        if self.config.pos_encodings == "learned":
            # scale by 1/sqrt(2) to maintain forward variance
            embedding = 0.707106781 * (embedding + self.embed_pos.embedding_weight.to(self.forward_dtype))

        # Scale
        return self.embed_scale * embedding

    def empty_carry(self, batch_size: int):
        return TinyRecursionModelInnerCarry(
            z_H=torch.empty(batch_size, self.config.seq_len + self.puzzle_emb_len, self.config.hidden_size,
                            dtype=self.forward_dtype),
            z_L=torch.empty(batch_size, self.config.seq_len + self.puzzle_emb_len, self.config.hidden_size,
                            dtype=self.forward_dtype),
        )

    def reset_carry(self, reset_flag: torch.Tensor, carry: TinyRecursionModelInnerCarry):
        return TinyRecursionModelInnerCarry(
            z_H=torch.where(reset_flag.view(-1, 1, 1), self.H_init, carry.z_H),
            z_L=torch.where(reset_flag.view(-1, 1, 1), self.L_init, carry.z_L),
        )

    def forward(self, carry: TinyRecursionModelInnerCarry, batch: Dict[str, torch.Tensor]) -> Tuple[TinyRecursionModelInnerCarry, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )

        # Input encoding
        input_embeddings = self._input_embeddings(batch["inputs"], batch["puzzle_identifiers"])

        # Forward iterations
        z_H, z_L = carry.z_H, carry.z_L
        # H_cycles-1 without grad
        with torch.no_grad():
            for _H_step in range(self.config.H_cycles-1):
                for _L_step in range(self.config.L_cycles):
                    z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
                z_H = self.L_level(z_H, z_L, **seq_info)
        # 1 with grad
        for _L_step in range(self.config.L_cycles):
            z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
        z_H = self.L_level(z_H, z_L, **seq_info)

        # LM Outputs
        new_carry = TinyRecursionModelInnerCarry(z_H=z_H.detach(), z_L=z_L.detach())  # New carry no grad

        # Two separate outputs for dual arithmetic results
        output_1 = self.lm_head_1(z_H)[:, self.puzzle_emb_len:]
        output_2 = self.lm_head_2(z_H)[:, self.puzzle_emb_len:]

        q_logits = self.q_head(z_H[:, 0]).to(torch.float32) # Q-head; uses the first puzzle_emb position

        return new_carry, (output_1, output_2), (q_logits[..., 0], q_logits[..., 1])


class TinyRecursionModel(nn.Module):
    def __init__(self, config: TinyRecursionModelConfig):
        super(TinyRecursionModel, self).__init__()

        self.config = config
        self.inner = TinyRecursionModelInner(self.config)

    @property
    def puzzle_emb(self):
        return self.inner.puzzle_emb

    def initial_carry(self, batch: Dict[str, torch.Tensor]):
        batch_size = batch["inputs"].shape[0]

        return TinyRecursionModelCarry(
            inner_carry=self.inner.empty_carry(batch_size),
            # Empty is expected, it will be reseted in first pass as all sequences are halted.
            steps=torch.zeros((batch_size,), dtype=torch.int32),
            halted=torch.ones((batch_size,), dtype=torch.bool),  # Default to halted
            current_data={k: torch.empty_like(v) for k, v in batch.items()}
        )

    def forward(self, carry: TinyRecursionModelCarry, batch: Dict[str, torch.Tensor]) -> Tuple[TinyRecursionModelCarry, Dict[str, torch.Tensor]]:
        # Update data, carry (removing halted sequences)
        new_inner_carry = self.inner.reset_carry(carry.halted, carry.inner_carry)

        new_steps = torch.where(carry.halted, 0, carry.steps)

        new_current_data = {k: torch.where(carry.halted.view((-1,) + (1,) * (batch[k].ndim - 1)), batch[k], v) for k, v
                            in carry.current_data.items()}

        new_inner_carry, (logits_1, logits_2), (q_halt_logits, q_continue_logits) = self.inner(new_inner_carry, new_current_data)

        outputs = {
            "logits_1": logits_1,
            "logits_2": logits_2,
            "q_halt_logits": q_halt_logits,
            "q_continue_logits": q_continue_logits
        }

        with torch.no_grad():
            # Step
            new_steps = new_steps + 1
            is_last_step = new_steps >= self.config.halt_max_steps

            halted = is_last_step

            # if training, and ACT is enabled
            if self.training and (self.config.halt_max_steps > 1):
                # Halt signal
                # NOTE: During evaluation, always use max steps, this is to guarantee the same halting steps inside a batch for batching purposes

                if self.config.no_ACT_continue:
                    halted = halted | (q_halt_logits > 0)
                else:
                    halted = halted | (q_halt_logits > q_continue_logits)

                # Exploration
                min_halt_steps = (torch.rand_like(
                    q_halt_logits) < self.config.halt_exploration_prob) * torch.randint_like(new_steps, low=2,
                                                                                             high=self.config.halt_max_steps + 1)
                halted = halted & (new_steps >= min_halt_steps)

                if not self.config.no_ACT_continue:
                    # Compute target Q
                    # NOTE: No replay buffer and target networks for computing target Q-value.
                    # As batch_size is large, there're many parallel envs.
                    # Similar concept as PQN https://arxiv.org/abs/2407.04811
                    _, _, (next_q_halt_logits, next_q_continue_logits) = self.inner(new_inner_carry,
                                                                                          new_current_data)
                    outputs["target_q_continue"] = torch.sigmoid(torch.where(is_last_step, next_q_halt_logits,
                                                                             torch.maximum(next_q_halt_logits,
                                                                                           next_q_continue_logits)))

        return TinyRecursionModelCarry(new_inner_carry, new_steps, halted, new_current_data), outputs


def s(x, epsilon=1e-30):
    return torch.where(
        x<0,
        1/(1-x+ epsilon),
        x + 1
    )


def log_stablemax(x, dim=-1):
    s_x = s(x)
    return torch.log(s_x/torch.sum(s_x, dim=dim, keepdim=True))


def stablemax_cross_entropy(logits, labels, ignore_index: int = -100, valid_mask=None):
    try:
        logprobs = log_stablemax(logits.to(torch.float64), dim=-1)
    except TypeError:
        logprobs = log_stablemax(logits.to(torch.float32), dim=-1)

    if valid_mask is None:
        valid_mask = (labels != ignore_index)
    transformed_labels = torch.where(valid_mask, labels, 0)
    prediction_logprobs = torch.gather(logprobs, index=transformed_labels.to(torch.long).unsqueeze(-1), dim=-1).squeeze(-1)

    return -torch.where(valid_mask, prediction_logprobs, 0)


class ACTLossHead(nn.Module):
    def __init__(self, model):
        super(ACTLossHead, self).__init__()
        self.model = model

    def initial_carry(self, *args, **kwargs):
        return self.model.initial_carry(*args, **kwargs)  # type: ignore

    def forward(
            self,
            return_keys: Sequence[str],
            # Model args
            **model_kwargs,
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], torch.Tensor]:
        # Model logits
        # B x SeqLen x D
        new_carry, outputs = self.model(**model_kwargs)
        labels = new_carry.current_data["labels"]

        with torch.no_grad():
            # Preds for both outputs
            outputs["preds_1"] = torch.argmax(outputs["logits_1"], dim=-1)
            outputs["preds_2"] = torch.argmax(outputs["logits_2"], dim=-1)

            # Correctness - we'll use the first output for now, but this should be customized based on your needs
            mask = (labels != IGNORE_LABEL_ID)
            loss_counts = mask.sum(-1)
            loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)  # Avoid NaNs in division

            # For now, consider sequence correct if either output is correct
            is_correct_1 = mask & (torch.argmax(outputs["logits_1"], dim=-1) == labels)
            is_correct_2 = mask & (torch.argmax(outputs["logits_2"], dim=-1) == labels)
            is_correct = is_correct_1 & is_correct_2  # Either output is correct
            seq_is_correct = is_correct.sum(-1) == loss_counts

            # Metrics (halted)
            valid_metrics = new_carry.halted & (loss_counts > 0)
            metrics = {
                "count": valid_metrics.sum(),

                "accuracy": torch.where(valid_metrics, (is_correct.to(torch.float32) / loss_divisor).sum(-1), 0).sum(),
                "exact_accuracy": (valid_metrics & seq_is_correct).sum(),

                "q_halt_accuracy": (valid_metrics & ((outputs["q_halt_logits"] >= 0) == seq_is_correct)).sum(),
                "steps": torch.where(valid_metrics, new_carry.steps, 0).sum(),
            }

        # Losses for both outputs
        lm_loss_1 = (stablemax_cross_entropy(outputs["logits_1"], labels, ignore_index=IGNORE_LABEL_ID,
                                valid_mask=mask) / loss_divisor).sum()
        lm_loss_2 = (stablemax_cross_entropy(outputs["logits_2"], labels, ignore_index=IGNORE_LABEL_ID,
                                valid_mask=mask) / loss_divisor).sum()

        # Sum of losses from both arithmetic results
        lm_loss = (lm_loss_1 + lm_loss_2)/2

        q_halt_loss = F.binary_cross_entropy_with_logits(outputs["q_halt_logits"],
                                                         seq_is_correct.to(outputs["q_halt_logits"].dtype),
                                                         reduction="sum")
        metrics.update({
            "lm_loss": lm_loss.detach(),
            "lm_loss_1": lm_loss_1.detach(),
            "lm_loss_2": lm_loss_2.detach(),
            "q_halt_loss": q_halt_loss.detach(),
        })
        # Q continue (bootstrapping target loss); Alexia: This fits Q-learning, but seems totally unecessary
        q_continue_loss = 0
        if "target_q_continue" in outputs:
            q_continue_loss = F.binary_cross_entropy_with_logits(outputs["q_continue_logits"],
                                                                 outputs["target_q_continue"], reduction="sum")

            metrics["q_continue_loss"] = q_continue_loss.detach()
        # Filter outputs for return
        detached_outputs = {k: outputs[k].detach() for k in return_keys if k in outputs}

        return new_carry, lm_loss + 0.5 * (
                    q_halt_loss + q_continue_loss), metrics, detached_outputs, new_carry.halted.all()