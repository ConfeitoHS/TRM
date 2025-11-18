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
    'max': 13,
}
op_range = (min(list(op_tokens.values())), max(list(op_tokens.values())))
equal_idx = 14
mask_idx = 15
pad_idx = 16
import random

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
    output_dir: str = "data/arith-nogen"
    sample_size: int = 100000
    num_examples: int = 1


    min_digits_train: int = 1  # Minimum number of digits per operand
    max_digits_train: int = 100  # Maximum digits for padding/vocab

    min_digits_test: int = 1  # Minimum number of digits per operand
    max_digits_test: int = 100  # Maximum digits for padding/vocab
    
    # Train operands range
    min_operands_train: int = 2
    max_operands_train: int = 2
    # Test operands range (for length generalization)
    min_operands_test: int = 2
    max_operands_test: int = 2
    # Fixed max sequence length (will be calculated based on max possible equation if None)
    # Max length = max_operands_test * max_digits + (max_operands_test - 1) + 1 (equal) + max_digits (answer)
    max_seq_len: Optional[int] = None  # If None, auto-calculate
    test_size: int= 10000
    ood_operator_combinations: Optional[list] = None  # List of operator combination strings like "+-m" or "M+-"
    
    allowed_ops: Optional[list] = None  # List of allowed operations (if None, use all)


def calculate_max_digit_len(input_sequence, label_sequence):
    """Calculate the maximum digit length among all operands and result in a sequence

    Args:
        input_sequence: The input sequence containing operands, operators, equal, and masks
        label_sequence: The label sequence containing the answer digits

    Returns:
        int: Maximum number of consecutive digits (operand or result length)
    """
    # Convert to lists if they're numpy arrays
    if hasattr(input_sequence, 'tolist'):
        input_seq = input_sequence.tolist()
    else:
        input_seq = list(input_sequence)

    if hasattr(label_sequence, 'tolist'):
        label_seq = label_sequence.tolist()
    else:
        label_seq = list(label_sequence)

    # Remove padding tokens
    input_seq = [x for x in input_seq if x != pad_idx]

    digit_lengths = []
    current_digit_count = 0

    # Analyze input sequence to find operand lengths
    for token in input_seq:
        if 0 <= token <= 9:  # Digit token
            current_digit_count += 1
        elif token in op_tokens.values() or token == equal_idx or token == mask_idx:  # Operator, equal, or mask
            if current_digit_count > 0:
                digit_lengths.append(current_digit_count)
                current_digit_count = 0

    # Add final operand if sequence ends with digits
    if current_digit_count > 0:
        digit_lengths.append(current_digit_count)

    # Calculate result length from labels (non -100 values)
    result_digits = [x for x in label_seq if x != -100 and 0 <= x <= 9]
    if result_digits:
        digit_lengths.append(len(result_digits))

    return max(digit_lengths) if digit_lengths else 0


def number_to_digits(num, num_digits=None):
    """Convert a number to a list of digit tokens with optional padding

    Args:
        num: The number to convert
        num_digits: The desired number of digits (will pad with leading zeros if needed).
                   If None, use actual number of digits without padding.
    """
    print(repr(num))
    if num_digits is None:
        # Use actual number of digits
        num_str = str(abs(num))  # Handle negative numbers
    else:
        if len(str(num)) > num_digits:
            num_str = str(num)[-num_digits:]  # Truncate to last num_digits
        else:
            num_str = str(num).zfill(num_digits)  # Pad with leading zeros
    return [int(d) for d in num_str]

def create_op_data(sample_size, num_examples, min_operands, max_operands, min_digits, max_digits, max_seq_len, ood_operator_combinations=None, is_test=False, allowed_ops=None):
    """
    Create arithmetic operation dataset with dynamic number of operands and digits

    Args:
        sample_size: Number of samples to generate
        num_examples: Number of examples per sample (currently unused, kept for compatibility)
        min_operands: Minimum number of operands
        max_operands: Maximum number of operands
        min_digits: Minimum number of digits per operand
        max_digits: Maximum number of digits per operand
        max_seq_len: Fixed maximum sequence length (for consistent padding across train/test)
        ood_operator_combinations: OOD operator combinations
        is_test: Whether this is test data
        allowed_ops: List of allowed operations (if None, use all primitive_ops)
    """
    inputs = []
    labels = []  # Will store variable-length digit sequences for answers

    # Determine which operations to use
    available_ops = allowed_ops if allowed_ops is not None else primitive_ops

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
    print(f"Available operations: {available_ops}")
    def generate_operand(num_digits):
        """Generate a random operand with specified number of digits"""
        
        return int(str(''.join([str(random.randint(1, 9))]+list([str(random.randint(0, 9)) for _ in range(num_digits-1)]))))
    

    def generate_operators(n_operands, use_ood=False):
        """Generate operator sequence based on OOD settings and allowed operations

        Args:
            n_operands: Number of operands (operators = n_operands - 1)
            use_ood: Whether to use OOD operator combinations
        """
        if use_ood and ood_op_sets:
            # Choose one of the OOD operator combinations
            chosen_ood_set = np.random.choice(len(ood_op_sets))
            ood_ops = ood_op_sets[chosen_ood_set]
            # Filter OOD ops to only include allowed operations
            filtered_ood_ops = [op for op in ood_ops if op in available_ops]
            if not filtered_ood_ops:
                # If no allowed ops in OOD set, fall back to available_ops
                return np.random.choice(available_ops, size=n_operands - 1)
            # Generate operators from the filtered OOD set
            return np.random.choice(filtered_ood_ops, size=n_operands - 1)
        else:
            # Generate from allowed operators, excluding OOD combinations
            if ood_op_sets and not use_ood:
                # Create valid operators by excluding OOD combinations
                # For simplicity, we'll generate random operators and check if they form an OOD combination
                max_attempts = 100
                for _ in range(max_attempts):
                    ops = np.random.choice(available_ops, size=n_operands - 1)
                    # Check if this combination matches any OOD set
                    is_ood_combo = False
                    for ood_set in ood_op_sets:
                        if len(ood_set) == len(ops) and all(op in ood_set for op in ops):
                            is_ood_combo = True
                            break
                    if not is_ood_combo:
                        return ops
                # If we can't find non-OOD combination, fall back to random
                return np.random.choice(available_ops, size=n_operands - 1)
            else:
                return np.random.choice(available_ops, size=n_operands - 1)

    def calculate_sequential_result(nums, ops, num_digits_list):
        """Calculate result with modulo based on the answer's digit count"""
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
        # Apply modulo to keep result within max_digits range
        
        if allowed_ops == ["add"]:
            return result  # No modulo for addition-only
        max_value = 10 ** max_digits
        return result % max_value

    for i in range(sample_size):
        # Sample random number of operands for this example
        n_operands = np.random.randint(min_operands, max_operands + 1)

        # Sample random number of digits for each operand
        num_digits_list = [np.random.randint(min_digits, max_digits + 1) for _ in range(n_operands)]

        # Generate operands with their respective digit counts
        query_nums = [generate_operand(num_digits_list[j]) for j in range(n_operands)] 

        # Generate operators
        query_ops = generate_operators(n_operands, use_ood=is_test)

        # Calculate sequential result
        query_answer = calculate_sequential_result(query_nums, query_ops, num_digits_list)

        # Determine answer digit count based on actual result (variable length)
        answer_digits = number_to_digits(query_answer)  # No padding - use actual digits
        answer_num_digits = len(answer_digits)

        # Build query sequence with mask for answer
        query_sequence = []
        for k in range(n_operands - 1):
            query_sequence.extend(number_to_digits(query_nums[k], num_digits_list[k]))
            query_sequence.append(op_tokens[query_ops[k]])
        query_sequence.extend(number_to_digits(query_nums[-1], num_digits_list[-1]))  # Last operand digits
        query_sequence.append(equal_idx)                        # Equal token
        query_sequence.extend([mask_idx] * answer_num_digits)   # Mask tokens for answer (variable length)

        inputs.append(query_sequence)

        # Store answer as digit sequence for labels
        labels.append(answer_digits)

    # Pad all sequences to fixed max_seq_len with random starting positions
    padded_inputs = []
    for seq in inputs:
        seq_len = len(seq)
        if seq_len > max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {max_seq_len}")

        # Calculate available space for left padding
        available_space = max_seq_len - seq_len

        # Random left padding (start position)
        left_pad = np.random.randint(0, available_space + 1)
        right_pad = available_space - left_pad

        # Create padded sequence: [left_pad] + seq + [right_pad]
        padded_seq = [pad_idx] * left_pad + seq + [pad_idx] * right_pad
        padded_inputs.append(padded_seq)

    # Convert to numpy arrays
    inputs_array = np.array(padded_inputs)
    # Labels are now variable length, so we return them as a list
    return inputs_array, labels


def create_symbolic_dataset(split: str, config: DataProcessConfig):
    # Determine if this is test split (for length generalization)
    is_test = (split == "test")
    sample_size = config.sample_size if not is_test else config.test_size

    # Calculate max_seq_len if not provided
    # Max equation: max_operands_test * max_digits (operands) + (max_operands_test - 1) (operators) + 1 (equal) + max_digits (answer)
    if config.max_seq_len is None:
        max_seq_len = (1+config.max_operands_test) * max(config.max_digits_train,config.max_digits_test) + (config.max_operands_test - 1) + 2
    else:
        max_seq_len = config.max_seq_len

    print(f"Using fixed max_seq_len: {max_seq_len}")

    # Use different operand ranges for train vs test
    if is_test:
        min_operands = config.min_operands_test
        max_operands = config.max_operands_test
        min_digits = config.min_digits_test
        max_digits = config.max_digits_test
    else:
        min_operands = config.min_operands_train
        max_operands = config.max_operands_train
        min_digits = config.min_digits_train
        max_digits = config.max_digits_train
    

    # Generate single dataset with mixed operations
    X, y = create_op_data(
        sample_size,
        config.num_examples,
        min_operands,
        max_operands,
        min_digits,
        max_digits,
        max_seq_len,
        config.ood_operator_combinations,
        is_test,
        config.allowed_ops
    )

    flatten_inputs = X
    # y now contains variable-length answer digit sequences
    print(flatten_inputs.shape)

    results = {k: [] for k in ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]}
    puzzle_id = 0
    example_id = 0

    results["puzzle_indices"].append(0)
    results["group_indices"].append(0)

    # Since y is now a list of variable-length answer sequences,
    # we need to create corresponding labels for each input
    for i, (orig_inp, answer_digits) in enumerate(zip(flatten_inputs, y)):
        results["inputs"].append(orig_inp)
        # Create label sequence matching input length, with -100 except at answer positions
        label_seq = np.full_like(orig_inp, -100)
        mask_positions = np.where(orig_inp == mask_idx)[0]
        if len(mask_positions) >= len(answer_digits):
            label_seq[mask_positions[:len(answer_digits)]] = answer_digits
        results["labels"].append(label_seq)

        example_id += 1
        puzzle_id += 1

        results["puzzle_indices"].append(example_id)
        results["puzzle_identifiers"].append(0)

        results["group_indices"].append(puzzle_id)
    

    def _seq_to_numpy(seq):
        arr = np.array(seq)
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
