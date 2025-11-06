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
    test_size: int=1000
    ood_operator_combinations: Optional[list] = None  # List of operator combination strings like "+-m" or "M+-"


def number_to_digits(num, max_digits):
    """Convert a number to a list of digit tokens with leading zero padding"""
    num_str = str(num).zfill(max_digits)  # Pad with leading zeros
    return [int(d) for d in num_str]

def create_op_data(sample_size, num_examples, n_operands, max_digits, ood_operator_combinations=None, is_test=False):
    # Calculate the maximum value based on number of digits
    max_value = 10 ** max_digits
    min_operand = 0

    # Calculate maximum sequence length
    # Each operand can have max_digits, plus operators, plus answer can have max_digits
    max_seq_len = n_operands * max_digits + (n_operands - 1) + max_digits
    inputs = []
    labels = np.zeros((sample_size, max_digits))  # Store digit sequences for answers
    # Parse operator combinations if provided
    ood_op_sets = []
    if ood_operator_combinations:
        for combo_str in ood_operator_combinations[0].split(','):
            # Parse combinations like "+-m" -> ["add", "sub", "min"]
            op_set = []
            for char in combo_str:
                if char == '+':
                    op_set.append('add')
                elif char == '-':
                    op_set.append('sub')
                elif char == 'm':
                    op_set.append('min')
                elif char == 'M':
                    op_set.append('max')
            ood_op_sets.append(op_set)
    
    print(f"OOD operator combinations: {ood_op_sets}")
    
    def generate_operand():
        return np.random.randint(min_operand, max_value)
    
    def generate_operators(use_ood=False):
        """Generate operator sequence based on OOD settings"""
        if use_ood and ood_op_sets:
            # Choose one of the OOD operator combinations
            chosen_ood_set = np.random.choice(len(ood_op_sets))
            ood_ops = ood_op_sets[chosen_ood_set]
            # Generate operators from the OOD set
            return np.random.choice(ood_ops, size=n_operands - 1)
        else:
            # Generate from all operators, excluding OOD combinations
            if ood_op_sets and not use_ood:
                # Create valid operators by excluding OOD combinations
                # For simplicity, we'll generate random operators and check if they form an OOD combination
                max_attempts = 100
                for _ in range(max_attempts):
                    ops = np.random.choice(primitive_ops, size=n_operands - 1)
                    # Check if this combination matches any OOD set
                    is_ood_combo = False
                    for ood_set in ood_op_sets:
                        if len(ood_set) == len(ops) and all(op in ood_set for op in ops):
                            is_ood_combo = True
                            break
                    if not is_ood_combo:
                        return ops
                # If we can't find non-OOD combination, fall back to random
                return np.random.choice(primitive_ops, size=n_operands - 1)
            else:
                return np.random.choice(primitive_ops, size=n_operands - 1)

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
        query_nums = np.array([generate_operand() for _ in range(n_operands)])
        query_ops = generate_operators(use_ood=is_test)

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
    sample_size = config.sample_size if not is_test else config.test_size
    # Generate single dataset with mixed operations
    X, y = create_op_data(sample_size, config.num_examples,
                         config.n_operands, config.max_digits,
                         config.ood_operator_combinations, is_test)
    
    flatten_inputs = X.reshape(sample_size, -1)
    flatten_labels = np.ones_like(flatten_inputs) * -100

    # Set labels for the answer digits (at mask token positions)
    for i in range(sample_size):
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
    #for (inputs, labels) in data.values():
    for orig_inp, orig_out in zip(flatten_inputs, flatten_labels):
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
