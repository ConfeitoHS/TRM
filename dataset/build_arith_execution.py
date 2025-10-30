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
min_value = 0

# Vocabulary: 0-9 (digits), then operators, equal, mask, pad
op_tokens = {
    'add': 10,
    'sub': 11,
    'min': 12,
    'max': 13
}
equal_idx = 14
mask_idx = 15
pad_idx = 16


def get_op(name):
    if name == 'add':
        return lambda *args: sum(args)
    elif name == 'sub':
        return lambda *args: args[0] - sum(args[1:]) if len(args) > 1 else args[0]
    elif name == 'min':
        return lambda *args: min(args)
    elif name == 'max':
        return lambda *args: max(args)
    else:
        raise ValueError


class DataProcessConfig(BaseModel):
    output_dir: str = "data/arith-execution"
    sample_size: int = 20000
    num_examples: int = 1
    n_operands: int = 3
    max_digits: int = 3
    ood_operand_ranges: Optional[list] = None  # List of (start, end) tuples for each operand's OOD range


def number_to_digits(num, max_digits):
    """Convert a number to a list of digit tokens with leading zero padding"""
    num_str = str(num).zfill(max_digits)  # Pad with leading zeros
    return [int(d) for d in num_str]

def create_op_data(sample_size, num_examples, n_operands, max_digits, ood_operand_ranges=None, is_test=False):
    # Calculate the maximum value based on number of digits
    max_value = 10 ** max_digits
    min_operand = 0

    # Calculate maximum sequence length
    # Each operand can have max_digits, plus operators, plus answer can have max_digits
    max_seq_len = n_operands * max_digits + (n_operands - 1) + max_digits
    inputs = []
    labels = np.zeros((sample_size, max_digits))  # Store digit sequences for answers
    ood_operand_ranges = [list(map(int,s.split(','))) for s in  ood_operand_ranges[0][1:-1].split('],[')]
    print(ood_operand_ranges)
    def generate_operand(operand_idx, use_ood=False):
        if use_ood and ood_operand_ranges and operand_idx < len(ood_operand_ranges):
            ood_start, ood_end = ood_operand_ranges[operand_idx]
            return np.random.randint(ood_start, ood_end + 1)
        else:
            # Generate from normal range, excluding OOD ranges
            if ood_operand_ranges and operand_idx < len(ood_operand_ranges) and not use_ood:
                ood_start, ood_end = ood_operand_ranges[operand_idx]
                # Create list of valid values excluding OOD range
                valid_values = list(range(min_operand, ood_start)) + list(range(ood_end + 1, max_value))
                if valid_values:
                    return np.random.choice(valid_values)
            return np.random.randint(min_operand, max_value)

    def calculate_sequential_result(nums, ops):
        result = nums[0]
        for i, op_name in enumerate(ops):
            op_func = get_op(op_name)
            if op_name in ['min', 'max']:
                result = op_func(result, nums[i + 1])
            else:  # add, sub
                if op_name == 'add':
                    result = result + nums[i + 1]
                elif op_name == 'sub':
                    result = result - nums[i + 1]
        return result % max_value

    for i in range(sample_size):
        example_sequences = []

        # n개의 예제 생성 (training examples use non-OOD ranges)
        # for j in range(num_examples):
        #     nums = np.array([generate_operand(k, use_ood=False) for k in range(n_operands)])
        #     ops = np.random.choice(primitive_ops, size=n_operands - 1)

        #     # Calculate sequential result
        #     answer = calculate_sequential_result(nums, ops)

        #     # Build sequence with digit tokens: [digits of num1, op1, digits of num2, op2, ..., digits of numN, =, digits of answer]
        #     sequence = []
        #     for k in range(n_operands - 1):
        #         sequence.extend(number_to_digits(nums[k]))
        #         sequence.append(op_tokens[ops[k]])
        #     sequence.extend(number_to_digits(nums[-1]))  # Last operand digits
        #     sequence.append(equal_idx)                   # Equal token
        #     sequence.extend(number_to_digits(answer))    # Answer digits

        #     example_sequences.append(sequence)

        # 1개의 쿼리 생성 (test uses OOD if specified)
        query_nums = np.array([generate_operand(k, use_ood=is_test) for k in range(n_operands)])
        query_ops = np.random.choice(primitive_ops, size=n_operands - 1)

        # Calculate sequential result
        query_answer = calculate_sequential_result(query_nums, query_ops)

        # Build query sequence with mask for answer
        query_sequence = []
        for k in range(n_operands - 1):
            query_sequence.extend(number_to_digits(query_nums[k], max_digits))
            query_sequence.append(op_tokens[query_ops[k]])
        query_sequence.extend(number_to_digits(query_nums[-1], max_digits))  # Last operand digits
        query_sequence.append(equal_idx)                        # Equal token
        query_sequence.extend([mask_idx]*max_digits)                         # Mask tokens for answer

        example_sequences.append(query_sequence)

        # Pad all sequences to same length
        max_len = max(len(seq) for seq in example_sequences)
        padded_sequences = []
        for seq in example_sequences:
            padded_seq = seq + [pad_idx] * (max_len - len(seq))
            padded_sequences.append(padded_seq)

        inputs.append(padded_sequences)
        # Store answer as digit sequence for labels
        answer_digits = number_to_digits(query_answer, max_digits)
        labels[i] = answer_digits

    # Convert to numpy array
    inputs = np.array(inputs)
    return inputs, labels


def create_symbolic_dataset(split: str, config: DataProcessConfig):
    # Calculate max_value based on digits for vocabulary sizing
    max_value = 10 ** config.max_digits

    # Determine if this is test split (for OOD operand ranges)
    is_test = (split == "test")

    # Generate single dataset with mixed operations
    X, y = create_op_data(config.sample_size, config.num_examples,
                         config.n_operands, config.max_digits,
                         config.ood_operand_ranges, is_test)

    flatten_inputs = X.reshape(config.sample_size, -1)
    flatten_labels = np.ones_like(flatten_inputs) * -100

    # Set labels for the answer digits (at mask token positions)
    for i in range(config.sample_size):
        # Find the positions of mask tokens and replace them with actual answer digits
        mask_positions = np.where(flatten_inputs[i] == mask_idx)[0]
        if len(mask_positions) >= len(y[i]):
            flatten_labels[i, mask_positions[:len(y[i])]] = y[i]

    data = {"mixed_ops": (flatten_inputs, flatten_labels)}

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
        vocab_size=pad_idx + 1,  # 0-9 (digits) + 4 ops + equal + mask + pad = 17 total
        pad_id=pad_idx,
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
