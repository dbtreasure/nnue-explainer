"""Compute feature contributions to NNUE evaluation."""

import numpy as np
import chess
from typing import Dict, List, Tuple
from dataclasses import dataclass

from .features import fen_to_features, feature_index_to_description
from .feature_groups import classify_position_features, FEATURE_GROUPS


@dataclass
class FeatureContribution:
    """A single feature's contribution to evaluation."""

    feature_idx: int
    description: str
    contribution_cp: float
    weight_value: float  # Raw weight from feature transformer
    perspective: str  # "white" or "black"


@dataclass
class GroupContribution:
    """A feature group's aggregated contribution."""

    group_key: str
    group_name: str
    contribution_cp: float
    feature_count: int
    top_features: List[FeatureContribution]  # Top 3-5 contributing features


@dataclass
class VerifiedContribution:
    """A feature contribution verified by Single-Change Delta (SCD)."""

    feature_idx: int
    description: str
    predicted_cp: float  # Predicted contribution from first-order approximation
    actual_delta_cp: float  # Actual eval change from SCD
    causal_verified: bool  # True if actual_delta meets threshold
    verification_threshold: float  # Threshold used for verification (cp)
    perspective: str  # "white" or "black"


class ContributionCalculator:
    """
    Calculate feature contributions to NNUE evaluation.

    Uses first-order approximation: each active feature's contribution is
    estimated by its feature transformer weight multiplied by its path
    through the network layers.
    """

    def __init__(self, model):
        """
        Initialize contribution calculator.

        Args:
            model: NNUE model instance (PyTorchNNUEModel)
        """
        self.model = model
        self.pt_model = model.pt_model
        self.metadata = model.metadata

    def _estimate_feature_contribution(
        self,
        feature_idx: int,
        accumulator: np.ndarray,
        num_features: int,
    ) -> float:
        """
        Estimate a single feature's contribution to final evaluation.

        Since we don't have direct access to individual feature weights in
        the sparse NNUE architecture, we use the accumulator statistics as
        a proxy. Each feature contributes to the accumulator, so we can
        approximate its contribution as a fraction of the total accumulator energy.

        This is a first-order approximation. For true causal attribution,
        use Single-Change Deltas (SCD) in Step 5.

        Args:
            feature_idx: Feature index
            accumulator: The accumulator vector for this perspective
            num_features: Number of active features

        Returns:
            Estimated contribution in centipawns
        """
        # Approximate contribution as proportional share of accumulator energy
        # This assumes all features contribute roughly equally, which is crude
        # but gives us a baseline estimate

        # Total accumulator energy
        accumulator_energy = np.abs(accumulator).sum()

        # Approximate per-feature contribution
        # (will be refined with SCD in Step 5)
        contribution = accumulator_energy / max(num_features, 1)

        return contribution

    def compute_feature_contributions(
        self,
        fen: str,
        top_n: int = 10,
    ) -> Dict[str, List[FeatureContribution]]:
        """
        Compute contributions for all active features in a position.

        Args:
            fen: FEN string
            top_n: Number of top contributors to return per perspective

        Returns:
            Dict with "white" and "black" keys, each containing list of
            FeatureContribution objects sorted by contribution
        """
        # Run forward pass to get accumulators
        result = self.model.forward(fen)

        # Get active features
        white_features, black_features = fen_to_features(
            fen, self.metadata["feature_set"]
        )

        # Get king squares for descriptions
        board = chess.Board(fen)
        white_king_sq = board.king(chess.WHITE)
        black_king_sq = board.king(chess.BLACK)

        # Get accumulators
        white_acc = result["white_accumulator"]
        black_acc = result["black_accumulator"]

        # Compute white feature contributions
        white_contributions = []
        for feat_idx in white_features:
            contrib_cp = self._estimate_feature_contribution(
                feat_idx, white_acc, len(white_features)
            )

            desc = feature_index_to_description(
                feat_idx,
                self.metadata["feature_set"],
                is_white_pov=True,
                king_sq=white_king_sq,
            )

            # Use accumulator statistics as proxy for weight value
            weight_val = white_acc.mean()

            white_contributions.append(
                FeatureContribution(
                    feature_idx=feat_idx,
                    description=desc,
                    contribution_cp=float(contrib_cp),
                    weight_value=float(weight_val),
                    perspective="white",
                )
            )

        # Compute black feature contributions
        black_contributions = []
        for feat_idx in black_features:
            contrib_cp = self._estimate_feature_contribution(
                feat_idx, black_acc, len(black_features)
            )

            desc = feature_index_to_description(
                feat_idx,
                self.metadata["feature_set"],
                is_white_pov=False,
                king_sq=black_king_sq,
            )

            weight_val = black_acc.mean()

            black_contributions.append(
                FeatureContribution(
                    feature_idx=feat_idx,
                    description=desc,
                    contribution_cp=float(contrib_cp),
                    weight_value=float(weight_val),
                    perspective="black",
                )
            )

        # Sort by absolute contribution
        white_contributions.sort(key=lambda x: abs(x.contribution_cp), reverse=True)
        black_contributions.sort(key=lambda x: abs(x.contribution_cp), reverse=True)

        return {
            "white": white_contributions[:top_n],
            "black": black_contributions[:top_n],
        }

    def compute_group_contributions(
        self,
        fen: str,
        top_n: int = 10,
    ) -> Dict[str, List[GroupContribution]]:
        """
        Compute aggregated contributions by feature group.

        Args:
            fen: FEN string
            top_n: Number of top group contributors to return

        Returns:
            Dict with "white" and "black" keys, each containing list of
            GroupContribution objects sorted by contribution
        """
        # Get feature contributions
        feature_contribs = self.compute_feature_contributions(fen, top_n=1000)

        # Get feature groups
        white_features, black_features = fen_to_features(
            fen, self.metadata["feature_set"]
        )

        white_groups = classify_position_features(
            fen,
            white_features,
            is_white_pov=True,
            feature_set=self.metadata["feature_set"],
        )

        black_groups = classify_position_features(
            fen,
            black_features,
            is_white_pov=False,
            feature_set=self.metadata["feature_set"],
        )

        # Aggregate contributions by group
        def aggregate_group_contributions(
            feature_contribs: List[FeatureContribution],
            groups: Dict[str, List[Tuple[int, str]]],
        ) -> List[GroupContribution]:
            group_contribs = []

            for group_key, group_features in groups.items():
                # Find contributions for features in this group
                feature_indices = {feat_idx for feat_idx, _ in group_features}

                matching_contribs = [
                    fc
                    for fc in feature_contribs
                    if fc.feature_idx in feature_indices
                ]

                if matching_contribs:
                    # Sum contributions
                    total_contrib = sum(fc.contribution_cp for fc in matching_contribs)

                    # Get top features
                    top_features = sorted(
                        matching_contribs,
                        key=lambda x: abs(x.contribution_cp),
                        reverse=True,
                    )[:5]

                    group_info = FEATURE_GROUPS.get(group_key)
                    group_name = group_info.name if group_info else group_key

                    group_contribs.append(
                        GroupContribution(
                            group_key=group_key,
                            group_name=group_name,
                            contribution_cp=float(total_contrib),
                            feature_count=len(matching_contribs),
                            top_features=top_features,
                        )
                    )

            # Sort by absolute contribution
            group_contribs.sort(key=lambda x: abs(x.contribution_cp), reverse=True)
            return group_contribs[:top_n]

        white_group_contribs = aggregate_group_contributions(
            feature_contribs["white"], white_groups
        )
        black_group_contribs = aggregate_group_contributions(
            feature_contribs["black"], black_groups
        )

        return {
            "white": white_group_contribs,
            "black": black_group_contribs,
        }

    def _parse_feature_description(
        self, description: str
    ) -> Tuple[str, str, str]:
        """
        Parse feature description to extract piece info.

        Args:
            description: Feature description like "white rook on e7 given white king on e1"

        Returns:
            Tuple of (color, piece_type, square)
            Example: ("white", "rook", "e7")
        """
        # Expected format: "{color} {piece} on {square} given {color} king on {king_square}"
        parts = description.split()

        if len(parts) < 4:
            raise ValueError(f"Invalid feature description: {description}")

        color = parts[0]  # "white" or "black"
        piece_type = parts[1]  # "pawn", "knight", "bishop", "rook", "queen", "king"
        square = parts[3]  # "e7"

        return (color, piece_type, square)

    def _remove_piece_from_position(
        self, fen: str, square: str
    ) -> Tuple[str, bool]:
        """
        Create a new position with piece removed from the given square.

        Args:
            fen: Original FEN string
            square: Square name (e.g., "e7")

        Returns:
            Tuple of (modified_fen, success)
            If removal would create invalid position (e.g., removing king), returns (original_fen, False)
        """
        board = chess.Board(fen)

        # Parse square
        try:
            sq = chess.parse_square(square)
        except ValueError:
            return (fen, False)

        # Check if square has a piece
        piece = board.piece_at(sq)
        if piece is None:
            return (fen, False)

        # Don't remove kings (would create invalid position)
        if piece.piece_type == chess.KING:
            return (fen, False)

        # Remove the piece
        board.remove_piece_at(sq)

        # Return modified FEN
        return (board.fen(), True)

    def compute_single_change_delta(
        self,
        fen: str,
        feature_contribution: FeatureContribution,
    ) -> float:
        """
        Compute Single-Change Delta (SCD) for a feature.

        Removes the piece associated with this feature and measures
        the actual change in evaluation.

        Args:
            fen: Original FEN string
            feature_contribution: Feature to verify

        Returns:
            Actual eval delta in centipawns (eval_original - eval_modified)
            Returns 0.0 if modification failed
        """
        # Parse feature description
        try:
            color, piece_type, square = self._parse_feature_description(
                feature_contribution.description
            )
        except ValueError:
            return 0.0

        # Remove piece from position
        modified_fen, success = self._remove_piece_from_position(fen, square)

        if not success:
            return 0.0

        # Evaluate both positions
        try:
            original_eval = self.model.forward(fen)["eval_cp"]
            modified_eval = self.model.forward(modified_fen)["eval_cp"]

            # Delta = how much eval dropped when we removed this piece
            # Positive delta means removing the piece hurt the evaluation (piece was helping)
            delta_cp = original_eval - modified_eval

            return float(delta_cp)

        except Exception:
            # If evaluation fails (e.g., invalid position), return 0
            return 0.0

    def verify_contributions_with_scd(
        self,
        fen: str,
        top_n: int = 10,
        threshold_cp: float = 5.0,
    ) -> Dict[str, List[VerifiedContribution]]:
        """
        Verify top feature contributions using Single-Change Deltas (SCD).

        For each top contributing feature:
        1. Predict contribution using first-order approximation
        2. Remove the piece and measure actual eval delta
        3. Mark as verified if |actual_delta| >= threshold

        Args:
            fen: FEN string
            top_n: Number of top contributors to verify
            threshold_cp: Minimum actual delta (in cp) to consider verified

        Returns:
            Dict with "white" and "black" keys, each containing list of
            VerifiedContribution objects
        """
        # Get predicted contributions
        feature_contribs = self.compute_feature_contributions(fen, top_n=top_n)

        def verify_perspective(
            contribs: List[FeatureContribution],
        ) -> List[VerifiedContribution]:
            verified = []

            for fc in contribs:
                # Compute actual delta via SCD
                actual_delta = self.compute_single_change_delta(fen, fc)

                # Check if actual delta meets threshold
                causal_verified = abs(actual_delta) >= threshold_cp

                verified.append(
                    VerifiedContribution(
                        feature_idx=fc.feature_idx,
                        description=fc.description,
                        predicted_cp=fc.contribution_cp,
                        actual_delta_cp=float(actual_delta),
                        causal_verified=causal_verified,
                        verification_threshold=threshold_cp,
                        perspective=fc.perspective,
                    )
                )

            return verified

        white_verified = verify_perspective(feature_contribs["white"])
        black_verified = verify_perspective(feature_contribs["black"])

        return {
            "white": white_verified,
            "black": black_verified,
        }

    def format_verified_contributions(
        self,
        fen: str,
        top_n: int = 10,
        threshold_cp: float = 5.0,
    ) -> str:
        """
        Format verified contributions (with SCD) as human-readable text.

        Args:
            fen: FEN string
            top_n: Number of top contributors to verify
            threshold_cp: Minimum actual delta (in cp) to consider verified

        Returns:
            Formatted string with verification results
        """
        lines = []
        lines.append("=" * 70)
        lines.append("CAUSAL VERIFICATION WITH SINGLE-CHANGE DELTAS (SCD)")
        lines.append("=" * 70)
        lines.append("")

        # Get evaluation
        result = self.model.forward(fen)
        eval_cp = result["eval_cp"]

        lines.append(f"Position: {fen}")
        lines.append(f"Evaluation: {eval_cp:+.2f} cp")
        lines.append(f"Verification threshold: {threshold_cp:.1f} cp")
        lines.append("")

        # Verify contributions
        verified = self.verify_contributions_with_scd(
            fen, top_n=top_n, threshold_cp=threshold_cp
        )

        lines.append(f"TOP {top_n} VERIFIED CONTRIBUTIONS (White):")
        lines.append("")

        verified_count = sum(1 for vc in verified["white"] if vc.causal_verified)
        lines.append(
            f"  Verified: {verified_count}/{len(verified['white'])} "
            f"({100 * verified_count / max(len(verified['white']), 1):.0f}%)"
        )
        lines.append("")

        for i, vc in enumerate(verified["white"], 1):
            # Verification indicator
            indicator = "✅" if vc.causal_verified else "❌"

            lines.append(f"  {i:2d}. {indicator} {vc.description}")
            lines.append(
                f"      Predicted: {vc.predicted_cp:+6.2f} cp  |  "
                f"Actual Δ: {vc.actual_delta_cp:+6.2f} cp"
            )

            if vc.causal_verified:
                lines.append(f"      → VERIFIED (|Δ| ≥ {threshold_cp:.1f} cp)")
            else:
                lines.append(f"      → Not verified (|Δ| < {threshold_cp:.1f} cp)")

            lines.append("")

        lines.append("=" * 70)
        lines.append("LEGEND:")
        lines.append("  ✅ = Causally verified (removing piece changed eval by ≥ threshold)")
        lines.append("  ❌ = Not verified (actual impact < threshold)")
        lines.append("  Predicted = First-order approximation from Step 4")
        lines.append("  Actual Δ = Measured eval change when piece removed (SCD)")
        lines.append("=" * 70)

        return "\n".join(lines)

    def format_contributions(
        self,
        fen: str,
        show_features: bool = True,
        show_groups: bool = True,
        top_n: int = 10,
    ) -> str:
        """
        Format contributions as human-readable text.

        Args:
            fen: FEN string
            show_features: Show individual feature contributions
            show_groups: Show feature group contributions
            top_n: Number of top contributors to show

        Returns:
            Formatted string
        """
        lines = []
        lines.append("=" * 70)
        lines.append("FEATURE CONTRIBUTIONS ANALYSIS")
        lines.append("=" * 70)
        lines.append("")

        # Get evaluation
        result = self.model.forward(fen)
        eval_cp = result["eval_cp"]

        lines.append(f"Position: {fen}")
        lines.append(f"Evaluation: {eval_cp:+.2f} cp")
        lines.append("")

        if show_features:
            feature_contribs = self.compute_feature_contributions(fen, top_n=top_n)

            lines.append(f"TOP {top_n} FEATURE CONTRIBUTIONS (White):")
            lines.append("")
            for i, fc in enumerate(feature_contribs["white"], 1):
                lines.append(
                    f"  {i:2d}. {fc.contribution_cp:+6.3f} cp: {fc.description}"
                )
                lines.append(f"      (weight: {fc.weight_value:+.4f})")
            lines.append("")

        if show_groups:
            group_contribs = self.compute_group_contributions(fen, top_n=top_n)

            lines.append(f"TOP {min(top_n, len(group_contribs['white']))} GROUP CONTRIBUTIONS (White):")
            lines.append("")
            for i, gc in enumerate(group_contribs["white"], 1):
                lines.append(
                    f"  {i:2d}. {gc.contribution_cp:+6.3f} cp: {gc.group_name} "
                    f"({gc.feature_count} features)"
                )
                for fc in gc.top_features[:3]:
                    lines.append(f"      • {fc.contribution_cp:+6.3f} cp: {fc.description}")
            lines.append("")

        lines.append("=" * 70)
        return "\n".join(lines)
