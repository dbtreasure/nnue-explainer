"""Test contribution calculator."""

import pytest
from pathlib import Path
from nnue_explainer.loader import load_nnue_model
from nnue_explainer.contributions import ContributionCalculator


NETWORK_PATH = Path(__file__).parent.parent / "networks" / "nn-37f18f62d772.nnue"
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.mark.skipif(not NETWORK_PATH.exists(), reason="Network file not available")
class TestContributionCalculator:
    """Test contribution calculator."""

    def test_calculator_initialization(self):
        """Should initialize calculator with model."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        assert calculator.model is model
        assert calculator.pt_model is model.pt_model

    def test_compute_feature_contributions(self):
        """Should compute feature contributions."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        result = calculator.compute_feature_contributions(STARTPOS, top_n=10)

        # Check structure
        assert "white" in result
        assert "black" in result
        assert isinstance(result["white"], list)
        assert isinstance(result["black"], list)

        # Should have contributions
        assert len(result["white"]) > 0
        assert len(result["black"]) > 0

        # Check contribution object structure
        fc = result["white"][0]
        assert hasattr(fc, "feature_idx")
        assert hasattr(fc, "description")
        assert hasattr(fc, "contribution_cp")
        assert hasattr(fc, "weight_value")
        assert hasattr(fc, "perspective")

        assert isinstance(fc.feature_idx, int)
        assert isinstance(fc.description, str)
        assert isinstance(fc.contribution_cp, float)
        assert fc.perspective == "white"

        print(f"  Top white contribution: {fc.contribution_cp:+.3f} cp: {fc.description}")

    def test_compute_group_contributions(self):
        """Should compute group contributions."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        result = calculator.compute_group_contributions(STARTPOS, top_n=10)

        # Check structure
        assert "white" in result
        assert "black" in result
        assert isinstance(result["white"], list)
        assert isinstance(result["black"], list)

        # Should have group contributions
        assert len(result["white"]) > 0

        # Check group contribution object structure
        gc = result["white"][0]
        assert hasattr(gc, "group_key")
        assert hasattr(gc, "group_name")
        assert hasattr(gc, "contribution_cp")
        assert hasattr(gc, "feature_count")
        assert hasattr(gc, "top_features")

        assert isinstance(gc.group_key, str)
        assert isinstance(gc.group_name, str)
        assert isinstance(gc.contribution_cp, float)
        assert isinstance(gc.feature_count, int)
        assert isinstance(gc.top_features, list)

        print(f"  Top group: {gc.group_name}: {gc.contribution_cp:+.3f} cp ({gc.feature_count} features)")

    def test_format_contributions(self):
        """Should format contributions as text."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        output = calculator.format_contributions(
            STARTPOS,
            show_features=True,
            show_groups=True,
            top_n=5,
        )

        # Check it's a string
        assert isinstance(output, str)
        assert len(output) > 0

        # Check expected content
        assert "FEATURE CONTRIBUTIONS ANALYSIS" in output
        assert "TOP" in output
        assert "cp" in output

        print("\n" + output)

    def test_position_with_rook_on_7th(self):
        """Should detect rook on 7th contribution."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

        group_contribs = calculator.compute_group_contributions(fen, top_n=10)

        # Should have contributions
        assert len(group_contribs["white"]) > 0

        # Check if rook on 7th is detected
        group_keys = [gc.group_key for gc in group_contribs["white"]]
        assert "ROOKS_ON_7TH" in group_keys

        # Find the rook on 7th group
        rook_group = next(gc for gc in group_contribs["white"] if gc.group_key == "ROOKS_ON_7TH")
        assert rook_group.feature_count > 0
        assert len(rook_group.top_features) > 0

        print(f"  Rook on 7th: {rook_group.contribution_cp:+.3f} cp ({rook_group.feature_count} features)")

    def test_contributions_sorted(self):
        """Contributions should be sorted by magnitude."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        result = calculator.compute_feature_contributions(STARTPOS, top_n=10)

        # Check sorting
        white_contribs = result["white"]
        for i in range(len(white_contribs) - 1):
            assert abs(white_contribs[i].contribution_cp) >= abs(white_contribs[i + 1].contribution_cp)

    def test_parse_feature_description(self):
        """Should parse feature descriptions correctly."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        # Test various descriptions
        color, piece, square = calculator._parse_feature_description(
            "white rook on e7 given white king on e1"
        )
        assert color == "white"
        assert piece == "rook"
        assert square == "e7"

        color, piece, square = calculator._parse_feature_description(
            "black knight on f6 given black king on e8"
        )
        assert color == "black"
        assert piece == "knight"
        assert square == "f6"

    def test_remove_piece_from_position(self):
        """Should remove piece from position."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        # Test removing a piece
        fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        modified_fen, success = calculator._remove_piece_from_position(fen, "e7")

        assert success is True
        assert "R" not in modified_fen.split()[0].split("/")[1]  # Rook removed from rank 7

    def test_remove_king_fails(self):
        """Should not allow removing king."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        fen = STARTPOS
        modified_fen, success = calculator._remove_piece_from_position(fen, "e1")

        assert success is False
        assert modified_fen == fen  # FEN unchanged

    def test_compute_single_change_delta(self):
        """Should compute single change delta."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        # Position with rook on 7th
        fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

        # Get feature contributions
        feature_contribs = calculator.compute_feature_contributions(fen, top_n=10)

        # Find a contribution (should be the rook on e7)
        fc = feature_contribs["white"][0]

        # Compute SCD
        delta = calculator.compute_single_change_delta(fen, fc)

        # Delta should be meaningful (removing rook should change eval)
        # We don't know exact value, but it should be non-zero
        assert isinstance(delta, float)
        print(f"  SCD for {fc.description}: {delta:+.2f} cp")

    def test_verify_contributions_with_scd(self):
        """Should verify contributions with SCD."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        # Position with rook on 7th (strong tactical feature)
        fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

        # Verify top 5 contributions
        verified = calculator.verify_contributions_with_scd(
            fen, top_n=5, threshold_cp=5.0
        )

        # Check structure
        assert "white" in verified
        assert "black" in verified
        assert isinstance(verified["white"], list)
        assert len(verified["white"]) == 5

        # Check verified contribution structure
        vc = verified["white"][0]
        assert hasattr(vc, "feature_idx")
        assert hasattr(vc, "description")
        assert hasattr(vc, "predicted_cp")
        assert hasattr(vc, "actual_delta_cp")
        assert hasattr(vc, "causal_verified")
        assert hasattr(vc, "verification_threshold")

        assert isinstance(vc.actual_delta_cp, float)
        assert isinstance(vc.causal_verified, bool)
        assert vc.verification_threshold == 5.0

        print(f"\n  Verified: {vc.description}")
        print(f"    Predicted: {vc.predicted_cp:+.2f} cp")
        print(f"    Actual Δ: {vc.actual_delta_cp:+.2f} cp")
        print(f"    Verified: {vc.causal_verified}")

    def test_format_verified_contributions(self):
        """Should format verified contributions."""
        model = load_nnue_model(NETWORK_PATH)
        calculator = ContributionCalculator(model)

        fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

        output = calculator.format_verified_contributions(fen, top_n=5, threshold_cp=5.0)

        # Check it's a string
        assert isinstance(output, str)
        assert len(output) > 0

        # Check expected content
        assert "CAUSAL VERIFICATION" in output
        assert "SINGLE-CHANGE DELTAS" in output
        assert "Verified:" in output
        assert "cp" in output

        print("\n" + output)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
