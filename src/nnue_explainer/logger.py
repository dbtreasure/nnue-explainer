"""Logger for NNUE forward pass analysis."""

import json
import chess
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np

from .features import feature_index_to_description
from .feature_groups import classify_position_features, get_feature_groups_summary


class NNUELogger:
    """
    Logger for NNUE model forward pass analysis.

    Dumps active features, accumulators, hidden layers, and evaluations
    for chess positions in human-readable and machine-readable formats.
    """

    def __init__(self, model):
        """
        Initialize logger with NNUE model.

        Args:
            model: NNUE model instance (PyTorchNNUEModel or NNUEModel)
        """
        self.model = model

    def log_position(
        self,
        fen: str,
        description: Optional[str] = None,
        output_format: str = "dict",
        include_descriptions: bool = True,
        include_groups: bool = True,
    ) -> Union[Dict, str]:
        """
        Log a single position's forward pass.

        Args:
            fen: FEN string
            description: Optional description of the position
            output_format: "dict", "json", or "text"
            include_descriptions: Include human-readable feature descriptions
            include_groups: Include feature group classification

        Returns:
            Position analysis in requested format
        """
        # Run forward pass
        result = self.model.forward(fen)

        # Get board and king squares for descriptions
        board = chess.Board(fen)
        white_king_sq = board.king(chess.WHITE)
        black_king_sq = board.king(chess.BLACK)

        # Feature descriptions (optional)
        white_descriptions = []
        black_descriptions = []

        if include_descriptions and white_king_sq is not None and black_king_sq is not None:
            feature_set = self.model.metadata["feature_set"]

            white_descriptions = [
                feature_index_to_description(
                    feat_idx, feature_set, True, white_king_sq
                )
                for feat_idx in result["active_features"]["white"]
            ]

            black_descriptions = [
                feature_index_to_description(
                    feat_idx, feature_set, False, black_king_sq
                )
                for feat_idx in result["active_features"]["black"]
            ]

        # Feature groups (optional)
        white_groups = {}
        black_groups = {}

        if include_groups:
            feature_set = self.model.metadata["feature_set"]

            white_groups = classify_position_features(
                fen,
                result["active_features"]["white"],
                is_white_pov=True,
                feature_set=feature_set,
            )

            black_groups = classify_position_features(
                fen,
                result["active_features"]["black"],
                is_white_pov=False,
                feature_set=feature_set,
            )

        # Build log entry
        log_entry = {
            "fen": fen,
            "description": description or "Unknown position",
            "eval_cp": float(result["eval_cp"]),
            "active_features": {
                "white": result["active_features"]["white"],
                "black": result["active_features"]["black"],
                "count_white": len(result["active_features"]["white"]),
                "count_black": len(result["active_features"]["black"]),
            },
            "feature_descriptions": {
                "white": white_descriptions,
                "black": black_descriptions,
            },
            "feature_groups": {
                "white": {
                    key: [(idx, desc) for idx, desc in features]
                    for key, features in white_groups.items()
                },
                "black": {
                    key: [(idx, desc) for idx, desc in features]
                    for key, features in black_groups.items()
                },
            },
            "accumulators": {
                "white": self._numpy_to_list(result["white_accumulator"]),
                "black": self._numpy_to_list(result["black_accumulator"]),
                "fused": self._numpy_to_list(result["fused_accumulator"]),
            },
            "hidden_layers": {
                "layer1": self._numpy_to_list(result["hidden1"]),
                "layer2": self._numpy_to_list(result["hidden2"]),
            },
            "metadata": {
                "feature_set": self.model.metadata["feature_set"],
                "l1_size": self.model.metadata["l1_size"],
            },
        }

        # Format output
        if output_format == "dict":
            return log_entry
        elif output_format == "json":
            return json.dumps(log_entry, indent=2)
        elif output_format == "text":
            return self._format_text(log_entry)
        else:
            raise ValueError(f"Unknown format: {output_format}")

    def log_positions(
        self,
        positions: List[tuple],
        output_file: Optional[Union[str, Path]] = None,
        output_format: str = "json",
    ) -> List[Dict]:
        """
        Log multiple positions.

        Args:
            positions: List of (description, fen) tuples
            output_file: Optional file to write to
            output_format: "json" or "jsonl" (JSON lines)

        Returns:
            List of log entries
        """
        logs = []

        for desc, fen in positions:
            log_entry = self.log_position(fen, description=desc, output_format="dict")
            logs.append(log_entry)

        if output_file:
            output_path = Path(output_file)

            if output_format == "json":
                with open(output_path, "w") as f:
                    json.dump(logs, f, indent=2)
            elif output_format == "jsonl":
                with open(output_path, "w") as f:
                    for log in logs:
                        f.write(json.dumps(log) + "\n")
            else:
                raise ValueError(f"Unknown format: {output_format}")

            print(f"Logged {len(logs)} positions to {output_path}")

        return logs

    def compare_positions(
        self,
        fen1: str,
        fen2: str,
        desc1: str = "Position 1",
        desc2: str = "Position 2",
    ) -> str:
        """
        Compare two positions side-by-side.

        Args:
            fen1: First FEN
            fen2: Second FEN
            desc1: Description of first position
            desc2: Description of second position

        Returns:
            Formatted comparison text
        """
        result1 = self.model.forward(fen1)
        result2 = self.model.forward(fen2)

        output = []
        output.append("=" * 80)
        output.append("POSITION COMPARISON")
        output.append("=" * 80)
        output.append("")

        # Positions
        output.append(f"{desc1:40} | {desc2}")
        output.append(f"{fen1:40} | {fen2}")
        output.append("")

        # Evaluations
        output.append("EVALUATIONS:")
        output.append(f"  {result1['eval_cp']:+8.2f} cp" + " " * 28 + f" | {result2['eval_cp']:+8.2f} cp")
        output.append(f"  Difference: {abs(result1['eval_cp'] - result2['eval_cp']):.2f} cp")
        output.append("")

        # Active features
        output.append("ACTIVE FEATURES:")
        w1, b1 = len(result1["active_features"]["white"]), len(result1["active_features"]["black"])
        w2, b2 = len(result2["active_features"]["white"]), len(result2["active_features"]["black"])
        output.append(f"  White: {w1:3d}" + " " * 33 + f" | {w2:3d}")
        output.append(f"  Black: {b1:3d}" + " " * 33 + f" | {b2:3d}")
        output.append("")

        # Accumulator statistics
        output.append("ACCUMULATOR STATISTICS:")
        for acc_name, key in [("White", "white_accumulator"), ("Black", "black_accumulator")]:
            acc1, acc2 = result1[key], result2[key]
            output.append(f"  {acc_name}:")
            output.append(f"    Mean:  {acc1.mean():8.3f}" + " " * 23 + f" | {acc2.mean():8.3f}")
            output.append(f"    Std:   {acc1.std():8.3f}" + " " * 23 + f" | {acc2.std():8.3f}")
            output.append(f"    Range: [{acc1.min():6.2f}, {acc1.max():6.2f}]" + " " * 12 +
                         f" | [{acc2.min():6.2f}, {acc2.max():6.2f}]")

        output.append("")
        output.append("=" * 80)

        return "\n".join(output)

    def _numpy_to_list(self, arr: Optional[np.ndarray]) -> Optional[List]:
        """Convert numpy array to list for JSON serialization."""
        if arr is None:
            return None
        return arr.tolist()

    def _format_text(self, log_entry: Dict) -> str:
        """Format log entry as human-readable text."""
        lines = []
        lines.append("=" * 70)
        lines.append("NNUE FORWARD PASS ANALYSIS")
        lines.append("=" * 70)
        lines.append("")

        # Header
        lines.append(f"Position: {log_entry['description']}")
        lines.append(f"FEN: {log_entry['fen']}")
        lines.append(f"Evaluation: {log_entry['eval_cp']:+.2f} cp")
        lines.append("")

        # Metadata
        lines.append("Model:")
        lines.append(f"  Feature set: {log_entry['metadata']['feature_set']}")
        lines.append(f"  L1 size: {log_entry['metadata']['l1_size']}")
        lines.append("")

        # Active features
        lines.append("Active Features:")
        lines.append(f"  White: {log_entry['active_features']['count_white']} features")
        lines.append(f"  Black: {log_entry['active_features']['count_black']} features")
        lines.append("")

        # Show first few features with descriptions
        white_descs = log_entry.get('feature_descriptions', {}).get('white', [])
        if white_descs:
            lines.append("  White features (first 10 with descriptions):")
            for i, desc in enumerate(white_descs[:10]):
                lines.append(f"    [{i}] {desc}")
            if len(white_descs) > 10:
                lines.append(f"    ... ({len(white_descs) - 10} more)")
        else:
            lines.append("  White features (first 10):")
            for i, feat in enumerate(log_entry['active_features']['white'][:10]):
                lines.append(f"    [{i}] {feat}")
            if log_entry['active_features']['count_white'] > 10:
                lines.append(f"    ... ({log_entry['active_features']['count_white'] - 10} more)")
        lines.append("")

        # Feature groups
        white_groups = log_entry.get('feature_groups', {}).get('white', {})
        if white_groups:
            lines.append("White Feature Groups:")
            from .feature_groups import FEATURE_GROUPS
            for group_key, features in sorted(white_groups.items()):
                if features:
                    group_info = FEATURE_GROUPS.get(group_key)
                    if group_info:
                        lines.append(f"  {group_info.name} ({len(features)} features):")
                        for idx, desc in features[:3]:
                            lines.append(f"    • {desc}")
                        if len(features) > 3:
                            lines.append(f"    ... and {len(features) - 3} more")
            lines.append("")

        # Accumulators
        lines.append("Accumulators:")
        for name in ["white", "black", "fused"]:
            acc = log_entry['accumulators'][name]
            if acc:
                arr = np.array(acc)
                lines.append(f"  {name.capitalize()}: shape {arr.shape}, "
                           f"range [{arr.min():.2f}, {arr.max():.2f}], "
                           f"mean {arr.mean():.2f}")
        lines.append("")

        # Hidden layers
        lines.append("Hidden Layers:")
        for name in ["layer1", "layer2"]:
            layer = log_entry['hidden_layers'][name]
            if layer:
                arr = np.array(layer)
                lines.append(f"  {name}: shape {arr.shape}, "
                           f"range [{arr.min():.2f}, {arr.max():.2f}], "
                           f"mean {arr.mean():.2f}")
        lines.append("")

        # Show actual values
        lines.append("White Accumulator (first 20 values):")
        acc_white = log_entry['accumulators']['white']
        for i in range(min(20, len(acc_white))):
            lines.append(f"  [{i:2d}] {acc_white[i]:8.4f}")
        if len(acc_white) > 20:
            lines.append(f"  ... ({len(acc_white) - 20} more)")
        lines.append("")

        lines.append("Hidden Layer 1 (all values):")
        h1 = log_entry['hidden_layers']['layer1']
        for i in range(len(h1)):
            lines.append(f"  [{i:2d}] {h1[i]:8.4f}")
        lines.append("")

        lines.append("Hidden Layer 2 (all values):")
        h2 = log_entry['hidden_layers']['layer2']
        for i in range(len(h2)):
            lines.append(f"  [{i:2d}] {h2[i]:8.4f}")
        lines.append("")

        lines.append("=" * 70)

        return "\n".join(lines)


def quick_log(model, fen: str, description: str = "Position") -> None:
    """
    Quick helper to log a position to console.

    Args:
        model: NNUE model
        fen: FEN string
        description: Position description
    """
    logger = NNUELogger(model)
    text = logger.log_position(fen, description, output_format="text")
    print(text)
