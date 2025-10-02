"""NNUE model implementation with full instrumentation."""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass

from .features import fen_to_features


@dataclass
class NNUEWeights:
    """Container for NNUE network weights."""

    # Feature transformer: 40960 inputs → 256 outputs per king
    ft_weights: np.ndarray  # shape: (40960, 256)
    ft_biases: np.ndarray  # shape: (256,)

    # Hidden layer 1: 512 → 32
    fc1_weights: np.ndarray  # shape: (512, 32)
    fc1_biases: np.ndarray  # shape: (32,)

    # Hidden layer 2: 32 → 32
    fc2_weights: np.ndarray  # shape: (32, 32)
    fc2_biases: np.ndarray  # shape: (32,)

    # Output layer: 32 → 1
    output_weights: np.ndarray  # shape: (32, 1)
    output_bias: np.ndarray  # shape: (1,)


def clipped_relu(x: np.ndarray, clip_max: float = 127.0) -> np.ndarray:
    """
    Clipped ReLU activation: clip(relu(x), 0, clip_max).

    Used in NNUE to simulate quantization bounds.

    Args:
        x: Input array
        clip_max: Maximum value to clip to (default 127 for int8 simulation)

    Returns:
        Clipped and activated array
    """
    return np.clip(np.maximum(0, x), 0, clip_max)


class NNUEModel:
    """
    NNUE model with full forward pass instrumentation.

    Architecture: Features → Accumulators → FC1 (32) → FC2 (32) → Output (1)
    Supports HalfKP and HalfKAv2_hm feature sets.
    """

    def __init__(self, weights: Optional[NNUEWeights] = None, feature_set: str = "HalfKP"):
        """
        Initialize NNUE model.

        Args:
            weights: Model weights. If None, uses random dummy weights.
            feature_set: "HalfKP" or "HalfKAv2_hm"
        """
        self.feature_set = feature_set

        if weights is None:
            self.weights = self._create_dummy_weights()
        else:
            self.weights = weights

    def _create_dummy_weights(self) -> NNUEWeights:
        """Create random weights for testing the pipeline."""
        np.random.seed(42)  # Reproducible for testing

        return NNUEWeights(
            ft_weights=np.random.randn(40960, 256).astype(np.float32) * 0.01,
            ft_biases=np.random.randn(256).astype(np.float32) * 0.01,
            fc1_weights=np.random.randn(512, 32).astype(np.float32) * 0.1,
            fc1_biases=np.random.randn(32).astype(np.float32) * 0.1,
            fc2_weights=np.random.randn(32, 32).astype(np.float32) * 0.1,
            fc2_biases=np.random.randn(32).astype(np.float32) * 0.1,
            output_weights=np.random.randn(32, 1).astype(np.float32) * 0.1,
            output_bias=np.array([0.0], dtype=np.float32),
        )

    def _compute_accumulator(self, feature_indices: List[int]) -> np.ndarray:
        """
        Compute accumulator for a set of active features.

        Args:
            feature_indices: List of active HalfKP feature indices

        Returns:
            256-dimensional accumulator vector
        """
        # Start with bias
        accumulator = self.weights.ft_biases.copy()

        # Add weights for each active feature
        for idx in feature_indices:
            accumulator += self.weights.ft_weights[idx]

        return accumulator

    def forward(self, fen: str) -> Dict[str, any]:
        """
        Run forward pass with full instrumentation.

        Args:
            fen: FEN string representing the position

        Returns:
            Dictionary containing:
                - fen: Input FEN
                - active_features: Dict with 'white' and 'black' feature lists
                - white_accumulator: 256-dim array
                - black_accumulator: 256-dim array
                - fused_accumulator: 512-dim array (concatenated)
                - hidden1: 32-dim array after first layer
                - hidden2: 32-dim array after second layer
                - eval_cp: Final evaluation in centipawns
        """
        # Step 1: Encode features using the model's feature set
        white_features, black_features = fen_to_features(fen, self.feature_set)

        # Step 2: Compute accumulators (one per king perspective)
        white_acc = self._compute_accumulator(white_features)
        black_acc = self._compute_accumulator(black_features)

        # Step 3: Fuse accumulators (concatenate)
        # Note: Order may matter for parity with Stockfish
        # Stockfish uses: [white_acc, black_acc] from white's perspective
        fused = np.concatenate([white_acc, black_acc])

        # Step 4: Hidden layer 1
        hidden1_pre = fused @ self.weights.fc1_weights + self.weights.fc1_biases
        hidden1 = clipped_relu(hidden1_pre)

        # Step 5: Hidden layer 2
        hidden2_pre = hidden1 @ self.weights.fc2_weights + self.weights.fc2_biases
        hidden2 = clipped_relu(hidden2_pre)

        # Step 6: Output layer
        eval_raw = (
            hidden2 @ self.weights.output_weights + self.weights.output_bias
        )[0]

        # Convert to centipawns (scaling TBD based on real network)
        eval_cp = float(eval_raw * 100)  # Placeholder scaling

        return {
            "fen": fen,
            "active_features": {
                "white": white_features,
                "black": black_features,
            },
            "white_accumulator": white_acc,
            "black_accumulator": black_acc,
            "fused_accumulator": fused,
            "hidden1": hidden1,
            "hidden2": hidden2,
            "eval_cp": eval_cp,
        }

    def eval(self, fen: str) -> float:
        """
        Quick eval function that just returns centipawn score.

        Args:
            fen: FEN string

        Returns:
            Evaluation in centipawns
        """
        return self.forward(fen)["eval_cp"]
