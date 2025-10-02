"""Tests for NNUE forward pass."""

import pytest
import numpy as np
from nnue_explainer.model import NNUEModel
from nnue_explainer.features import fen_to_halfkp_indices, halfkp_index_to_description


# Standard starting position
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class TestHalfKPFeatures:
    """Test HalfKP feature encoding."""

    def test_startpos_feature_count(self):
        """Starting position should have 32 pieces (30 non-kings)."""
        white_features, black_features = fen_to_halfkp_indices(STARTPOS)

        # 30 non-king pieces (16 pawns + 4 rooks + 4 knights + 4 bishops + 2 queens)
        assert len(white_features) == 30
        assert len(black_features) == 30

    def test_feature_indices_in_range(self):
        """All feature indices should be in valid range [0, 40959]."""
        white_features, black_features = fen_to_halfkp_indices(STARTPOS)

        for idx in white_features + black_features:
            assert 0 <= idx < 40960

    def test_feature_description(self):
        """Feature description should be human-readable."""
        # Test a known index
        desc = halfkp_index_to_description(0)
        assert "pawn" in desc or "knight" in desc or "bishop" in desc
        assert "on" in desc
        assert "given king" in desc


class TestNNUEModel:
    """Test NNUE model forward pass."""

    def test_model_initialization(self):
        """Model should initialize with dummy weights."""
        model = NNUEModel()
        assert model.weights is not None
        assert model.weights.ft_weights.shape == (40960, 256)
        assert model.weights.ft_biases.shape == (256,)

    def test_forward_pass_structure(self):
        """Forward pass should return all expected intermediate values."""
        model = NNUEModel()
        result = model.forward(STARTPOS)

        # Check all expected keys
        expected_keys = {
            "fen",
            "active_features",
            "white_accumulator",
            "black_accumulator",
            "fused_accumulator",
            "hidden1",
            "hidden2",
            "eval_cp",
        }
        assert set(result.keys()) == expected_keys

        # Check shapes
        assert result["white_accumulator"].shape == (256,)
        assert result["black_accumulator"].shape == (256,)
        assert result["fused_accumulator"].shape == (512,)
        assert result["hidden1"].shape == (32,)
        assert result["hidden2"].shape == (32,)
        assert isinstance(result["eval_cp"], float)

    def test_forward_pass_deterministic(self):
        """Same position should give same eval (dummy weights are seeded)."""
        model1 = NNUEModel()
        model2 = NNUEModel()

        eval1 = model1.eval(STARTPOS)
        eval2 = model2.eval(STARTPOS)

        assert eval1 == eval2

    def test_different_positions_different_evals(self):
        """Different positions should (likely) give different evals."""
        model = NNUEModel()

        eval_startpos = model.eval(STARTPOS)
        eval_after_e4 = model.eval(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
        )

        # With random weights, these should be different
        # (could theoretically be same, but extremely unlikely)
        assert eval_startpos != eval_after_e4

    def test_clipped_relu_in_hidden_layers(self):
        """Hidden layer activations should be clipped to [0, 127]."""
        model = NNUEModel()
        result = model.forward(STARTPOS)

        # Check that activations are within clipped ReLU bounds
        assert np.all(result["hidden1"] >= 0)
        assert np.all(result["hidden1"] <= 127)
        assert np.all(result["hidden2"] >= 0)
        assert np.all(result["hidden2"] <= 127)

    def test_empty_board_raises(self):
        """Board without kings should raise an error."""
        with pytest.raises(ValueError, match="both kings"):
            # Position with no kings
            model = NNUEModel()
            model.eval("8/8/8/8/8/8/8/8 w - - 0 1")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
