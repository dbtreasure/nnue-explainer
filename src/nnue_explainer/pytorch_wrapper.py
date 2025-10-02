"""PyTorch NNUE model wrapper for inference."""

import torch
import numpy as np
import chess
from typing import Dict, List

from .features import fen_to_features


class PyTorchNNUEModel:
    """
    Wrapper around PyTorch NNUE model for inference.

    Uses the PyTorch model's forward pass directly but provides
    a simple FEN → eval interface with intermediate activation extraction.
    """

    def __init__(self, pt_model, feature_set, metadata: dict):
        """
        Initialize PyTorch NNUE wrapper.

        Args:
            pt_model: PyTorch NNUEModel instance
            feature_set: Feature set object from nnue-pytorch
            metadata: Metadata dict with description, l1_size, etc.
        """
        self.pt_model = pt_model
        self.feature_set = feature_set
        self.metadata = metadata
        self.pt_model.eval()  # Set to evaluation mode

        # Storage for intermediate activations
        self.activations = {}

        # Register hooks to capture intermediate activations
        def make_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    # Store tuple outputs as list
                    self.activations[name] = [o.detach().cpu().numpy() if torch.is_tensor(o) else o for o in output]
                else:
                    self.activations[name] = output.detach().cpu().numpy()
            return hook

        # Hook the feature transformer (outputs white and black accumulators)
        self.pt_model.input.register_forward_hook(make_hook("feature_transformer"))

        # Hook the layer stacks
        self.pt_model.layer_stacks.l1.register_forward_hook(make_hook("l1"))
        self.pt_model.layer_stacks.l2.register_forward_hook(make_hook("l2"))
        self.pt_model.layer_stacks.output.register_forward_hook(make_hook("output"))

    def _board_to_tensors(self, board: chess.Board):
        """
        Convert board to PyTorch tensors needed for forward pass.

        Args:
            board: chess.Board instance

        Returns:
            Tuple of tensors for forward pass
        """
        # Determine side to move
        us = torch.tensor([[1.0 if board.turn == chess.WHITE else 0.0]], dtype=torch.float32)
        them = 1.0 - us

        # Get feature indices using our encoder
        white_features, black_features = fen_to_features(
            board.fen(), self.metadata["feature_set"]
        )

        # For simplicity with sparse features, use all-ones values
        white_indices = torch.tensor([white_features], dtype=torch.int32)
        white_values = torch.ones(1, len(white_features), dtype=torch.float32)

        black_indices = torch.tensor([black_features], dtype=torch.int32)
        black_values = torch.ones(1, len(black_features), dtype=torch.float32)

        # PSQT and layer stack indices (use 0 for now - single bucket)
        psqt_indices = torch.tensor([0], dtype=torch.int32)
        layer_stack_indices = torch.tensor([0], dtype=torch.int32)

        return (
            us,
            them,
            white_indices,
            white_values,
            black_indices,
            black_values,
            psqt_indices,
            layer_stack_indices,
        )

    @torch.no_grad()
    def forward(self, fen: str) -> Dict[str, any]:
        """
        Run forward pass on a FEN position.

        Args:
            fen: FEN string

        Returns:
            Dictionary with eval and intermediate activations
        """
        board = chess.Board(fen)

        # Clear previous activations
        self.activations.clear()

        # Convert to tensors
        tensors = self._board_to_tensors(board)

        # Run PyTorch forward pass (hooks will capture activations)
        output = self.pt_model(*tensors)

        # Convert output to centipawns (Stockfish scaling)
        eval_cp = float(output[0][0].item())

        # Get feature lists
        white_features, black_features = fen_to_features(fen, self.metadata["feature_set"])

        # Extract accumulators from feature transformer output
        ft_output = self.activations.get("feature_transformer", [None, None])
        white_acc = ft_output[0][0] if ft_output[0] is not None else None  # Remove batch dimension
        black_acc = ft_output[1][0] if ft_output[1] is not None else None

        # Fuse accumulators
        fused_acc = None
        if white_acc is not None and black_acc is not None:
            fused_acc = np.concatenate([white_acc, black_acc])

        # Extract hidden layer activations
        l1_output = self.activations.get("l1")
        hidden1 = l1_output[0] if l1_output is not None else None  # Remove batch dimension

        l2_output = self.activations.get("l2")
        hidden2 = l2_output[0] if l2_output is not None else None

        return {
            "fen": fen,
            "active_features": {
                "white": white_features,
                "black": black_features,
            },
            "eval_cp": eval_cp,
            "white_accumulator": white_acc,
            "black_accumulator": black_acc,
            "fused_accumulator": fused_acc,
            "hidden1": hidden1,
            "hidden2": hidden2,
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
