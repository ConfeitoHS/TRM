from typing import Optional
import os
import csv
import json
import numpy as np
from itertools import product
from argdantic import ArgParser
from pydantic import BaseModel
from tqdm import tqdm
from huggingface_hub import hf_hub_download

from common import PuzzleDatasetMetadata


cli = ArgParser()

primitive_ops = ['add', 'sub', 'min', 'max']
min_value = 27
mask_idx = 28
pad_idx = 29


def get_op(name):
    if name == 'add':
        return np.add
    elif name == 'sub':
        return np.subtract
    elif name == 'min':
        return min
    elif name == 'max':
        return max
    else:
        raise ValueError


class DataProcessConfig(BaseModel):
    output_dir: str = "data/arith-mnist-4shots-ood-sub-add"
    ood_op: Optional[str] = None
    sample_size: int = 20000
    num_examples: int = 4


def create_op_data(op_name, sample_size, num_examples):
    op1, op2 = op_name.split('_')
    op1 = get_op(op1) if len(op1) else None
    op2 = get_op(op2) if len(op2) else None

    n_num = 3 if op1 is not None and op2 is not None else 2

    pad = np.array([pad_idx])

    # 최종 데이터 행렬과 정답 벡터 초기화
    inputs = np.zeros((sample_size, num_examples + 1, 4))
    labels = np.zeros(sample_size)
    for i in range(sample_size):
        # n개의 예제 생성
        for j in range(num_examples):
            # -9 ~ 9 사이의 정수 2 or 3개를 무작위로 생성
            nums = np.random.randint(-9, 10, size=n_num)

            # 선택된 연산 규칙에 따라 정답 계산
            if n_num == 2:
                binary_op = op1 or op2
                answer = binary_op(nums[0], nums[1])

            else:
                intermediate = op1(nums[0], nums[1])

                answer = op2(intermediate, nums[2])

            if n_num == 2:
                if op2 is None:
                    nums = np.concatenate([nums, pad])
                else:
                    nums = np.concatenate([pad, nums])

            inputs[i, j, :-1] = nums
            inputs[i, j, -1] = answer

        # 1개의 쿼리 생성
        query_nums = np.random.randint(-9, 10, size=n_num)

        # 쿼리 문제에 대한 정답 계산
        if n_num == 2:
            binary_op = op1 or op2
            query_answer = binary_op(query_nums[0], query_nums[1])

        else:
            query_intermediate = op1(query_nums[0], query_nums[1])

            query_answer = op2(query_intermediate, query_nums[2])

        if n_num == 2:
            if op2 is None:
                query_nums = np.concatenate([query_nums, pad])
            else:
                query_nums = np.concatenate([pad, query_nums])

        inputs[i, -1, :-1] = query_nums
        # mask token for target
        inputs[i, -1, -1] = mask_idx

        labels[i] = query_answer

    return inputs, labels


def create_symbolic_dataset(split: str, config: DataProcessConfig):
    if split == "test" and config.ood_op is not None:
        ops_combs = [config.ood_op]
    else:
        ops_combs = [f'{op1}_{op2}' for op1, op2 in product(primitive_ops, repeat=2)]

        ops_combs += [f'{op}_' for op in primitive_ops]
        ops_combs += [f'_{op}' for op in primitive_ops]

        if config.ood_op is not None:
            ops_combs.remove(config.ood_op)

            assert config.ood_op not in ops_combs

    data = dict()
    for op_comb in ops_combs:
        X, y = create_op_data(op_comb, config.sample_size, config.num_examples)

        flatten_inputs = X.reshape(config.sample_size, -1) + min_value
        flatten_labels = np.ones_like(flatten_inputs) * -100
        flatten_labels[:, -1] = y + min_value

        data[op_comb] = (flatten_inputs, flatten_labels)

    results = {k: [] for k in ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]}
    puzzle_id = 0
    example_id = 0

    results["puzzle_indices"].append(0)
    results["group_indices"].append(0)
    for op_comb, (inputs, labels) in data.items():
        for orig_inp, orig_out in zip(inputs, labels):
            results["inputs"].append(orig_inp)
            results["labels"].append(orig_out)

            example_id += 1
            puzzle_id += 1

            results["puzzle_indices"].append(example_id)
            results["puzzle_identifiers"].append(0)

        results["group_indices"].append(puzzle_id)

    def _seq_to_numpy(seq):
        arr = np.concatenate(seq).reshape(len(seq), -1)

        # assert np.all(((arr >= 0) & (arr <= pad_idx + min_value)) | (arr == -100))
        return arr

    results = {
        "inputs": _seq_to_numpy(results["inputs"]),
        "labels": _seq_to_numpy(results["labels"]),

        "group_indices": np.array(results["group_indices"], dtype=np.int32),
        "puzzle_indices": np.array(results["puzzle_indices"], dtype=np.int32),
        "puzzle_identifiers": np.array(results["puzzle_identifiers"], dtype=np.int32),
    }

    # Metadata
    metadata = PuzzleDatasetMetadata(
        seq_len=results["inputs"].shape[1],
        vocab_size=pad_idx + min_value + 2,
        pad_id=pad_idx + min_value + 1,
        ignore_label_id=-100,
        blank_identifier_id=0,
        num_puzzle_identifiers=1,
        total_groups=len(results["group_indices"]) - 1,
        mean_puzzle_examples=1,
        total_puzzles=len(results["group_indices"]) - 1,
        sets=["all"]
    )

    # Save metadata as JSON.
    save_dir = os.path.join(config.output_dir, split)
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "dataset.json"), "w") as f:
        json.dump(metadata.model_dump(), f)

    # Save data
    for k, v in results.items():
        np.save(os.path.join(save_dir, f"all__{k}.npy"), v)

    # Save IDs mapping (for visualization only)
    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)


@cli.command(singleton=True)
def preprocess_data(config: DataProcessConfig):
    create_symbolic_dataset("train", config)
    create_symbolic_dataset("test", config)


if __name__ == "__main__":
    cli()
