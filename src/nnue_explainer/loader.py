"""NNUE model loader using vendored nnue-pytorch."""

import torch
import numpy as np
from pathlib import Path
from typing import Tuple

from .model import NNUEModel, NNUEWeights
from .vendor import model as M


def load_nnue_weights(nnue_path: str | Path, l1_size: int = 256) -> Tuple[NNUEWeights, dict]:
    """
    Load NNUE network weights from a .nnue file using vendored nnue-pytorch.

    Args:
        nnue_path: Path to .nnue file
        l1_size: Size of L1 layer (default 256 for older nets, can be 2048+ for newer)

    Returns:
        Tuple of (NNUEWeights object, metadata dict)
    """
    nnue_path = Path(nnue_path)

    # Try different feature sets and L1 sizes
    feature_set_names = ["HalfKAv2_hm", "HalfKA"]
    # Try common sizes + a range for auto-detection
    if l1_size == 256:
        # Try every value from 128 to 512 to find exact match
        l1_sizes_to_try = list(range(128, 513))
    else:
        l1_sizes_to_try = [l1_size]

    reader = None
    last_error = None
    successful_fs = None
    successful_l1 = None

    for l1 in l1_sizes_to_try:
        for fs_name in feature_set_names:
            try:
                feature_set = M.get_feature_set_from_name(fs_name)
                with open(nnue_path, "rb") as f:
                    reader = M.NNUEReader(
                        f,
                        feature_set,
                        M.ModelConfig(L1=l1),
                        M.QuantizationConfig(),
                    )
                print(f"Successfully loaded with feature set: {fs_name}, L1={l1}")
                successful_fs = fs_name
                successful_l1 = l1
                break
            except Exception as e:
                last_error = e
                continue
        if reader is not None:
            break

    if reader is None:
        raise ValueError(f"Could not load network with any feature set/L1 combination. Last error: {last_error}")

    pt_model = reader.model
    description = reader.description

    metadata = {
        "description": description,
        "l1_size": successful_l1,
        "feature_set": successful_fs,
    }

    print(f"Loaded NNUE: {description}")

    # Convert to numpy arrays
    # Feature transformer
    ft_weights = pt_model.input.weight.detach().numpy()
    ft_biases = pt_model.input.bias.detach().numpy()

    # Check if we need to transpose based on actual shape
    # We want shape (num_features, L1) for our accumulator computation
    # DoubleFeatureTransformerSlice: (num_features, L1) - correct as-is
    # Regular Linear: (L1, num_features) - needs transpose
    if ft_weights.shape[0] < ft_weights.shape[1]:
        # Shape is (L1, num_features), transpose to (num_features, L1)
        ft_weights = ft_weights.T

    # FC layers (layer_stacks)
    # The nnue model has layer_stacks which contains the hidden layers
    # Structure: layer_stacks.l1, layer_stacks.l2, layer_stacks.output
    # Each l1 stack takes 2*L1 inputs (fused accumulators from both kings)

    layer_stack = pt_model.layer_stacks

    # FC layers use FactorizedStackedLinear which has a .linear attribute
    # FC1: 2*L1 -> 32 (or different output size)
    fc1_weights = layer_stack.l1.linear.weight.detach().numpy()  # Shape: (32, 2*L1)
    fc1_biases = layer_stack.l1.linear.bias.detach().numpy()  # Shape: (32,)

    # FC2: 32 -> 32
    fc2_weights = layer_stack.l2.linear.weight.detach().numpy()  # Shape: (32, 32)
    fc2_biases = layer_stack.l2.linear.bias.detach().numpy()  # Shape: (32,)

    # Output: 32 -> 1
    output_weights = layer_stack.output.linear.weight.detach().numpy()  # Shape: (1, 32)
    output_bias = layer_stack.output.linear.bias.detach().numpy()  # Shape: (1,)

    # Transpose to match our expected shapes (input_dim, output_dim)
    fc1_weights = fc1_weights.T  # (2*L1, 32)
    fc2_weights = fc2_weights.T  # (32, 32)
    output_weights = output_weights.T  # (32, 1)

    weights = NNUEWeights(
        ft_weights=ft_weights.astype(np.float32),
        ft_biases=ft_biases.astype(np.float32),
        fc1_weights=fc1_weights.astype(np.float32),
        fc1_biases=fc1_biases.astype(np.float32),
        fc2_weights=fc2_weights.astype(np.float32),
        fc2_biases=fc2_biases.astype(np.float32),
        output_weights=output_weights.astype(np.float32),
        output_bias=output_bias.astype(np.float32),
    )

    return weights, metadata


def load_nnue_model(nnue_path: str | Path, l1_size: int = 256, use_pytorch: bool = True) -> NNUEModel:
    """
    Load a complete NNUE model from a .nnue file.

    Args:
        nnue_path: Path to .nnue file
        l1_size: Size of L1 layer (default 256)
        use_pytorch: If True, keep PyTorch model for forward pass

    Returns:
        NNUEModel instance with loaded weights
    """
    nnue_path = Path(nnue_path)

    # Load with PyTorch
    feature_set_names = ["HalfKAv2_hm", "HalfKA"]
    if l1_size == 256:
        l1_sizes_to_try = list(range(128, 513))
    else:
        l1_sizes_to_try = [l1_size]

    reader = None
    successful_fs = None
    successful_l1 = None

    for l1 in l1_sizes_to_try:
        for fs_name in feature_set_names:
            try:
                feature_set = M.get_feature_set_from_name(fs_name)
                with open(nnue_path, "rb") as f:
                    reader = M.NNUEReader(
                        f,
                        feature_set,
                        M.ModelConfig(L1=l1),
                        M.QuantizationConfig(),
                    )
                print(f"Successfully loaded with feature set: {fs_name}, L1={l1}")
                successful_fs = fs_name
                successful_l1 = l1
                break
            except Exception as e:
                continue
        if reader is not None:
            break

    if reader is None:
        raise ValueError("Could not load network")

    pt_model = reader.model
    description = reader.description

    metadata = {
        "description": description,
        "l1_size": successful_l1,
        "feature_set": successful_fs,
    }

    print(f"Loaded NNUE: {description}")

    # Create wrapper
    if use_pytorch:
        from .pytorch_wrapper import PyTorchNNUEModel
        model = PyTorchNNUEModel(pt_model, feature_set, metadata)
    else:
        # Legacy: extract weights
        weights, _ = load_nnue_weights(nnue_path, l1_size)
        model = NNUEModel(weights, feature_set=metadata["feature_set"])
        model.metadata = metadata

    return model
