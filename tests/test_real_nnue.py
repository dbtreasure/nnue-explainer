"""Test loading real NNUE network."""

import pytest
from pathlib import Path
from nnue_explainer.loader import load_nnue_model


NETWORK_PATH = Path(__file__).parent.parent / "networks" / "nn-37f18f62d772.nnue"
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.mark.skipif(not NETWORK_PATH.exists(), reason="Network file not downloaded")
class TestRealNNUE:
    """Test loading and running real NNUE network."""

    def test_load_network(self):
        """Should successfully load .nnue file."""
        model = load_nnue_model(NETWORK_PATH)

        assert model is not None
        assert hasattr(model, "metadata")
        assert hasattr(model, "pt_model")

        # Check metadata
        assert model.metadata["l1_size"] is not None
        assert model.metadata["feature_set"] is not None

        print(f"  L1 size: {model.metadata['l1_size']}")
        print(f"  Feature set: {model.metadata['feature_set']}")
        print(f"  PyTorch model: {type(model.pt_model).__name__}")

    def test_forward_pass_with_real_weights(self):
        """Should run forward pass with real weights without errors."""
        model = load_nnue_model(NETWORK_PATH)

        result = model.forward(STARTPOS)

        # Check structure
        assert "eval_cp" in result
        assert "active_features" in result
        assert "white_accumulator" in result
        assert "black_accumulator" in result

        # Check eval is reasonable (not NaN, not infinity)
        eval_cp = result["eval_cp"]
        assert not isinstance(eval_cp, complex)
        assert abs(eval_cp) < 10000  # Sanity check

        print(f"Starting position eval: {eval_cp:.2f} cp")

    def test_eval_quick_method(self):
        """Quick eval method should work."""
        model = load_nnue_model(NETWORK_PATH)

        eval_cp = model.eval(STARTPOS)

        assert abs(eval_cp) < 10000
        print(f"Eval: {eval_cp:.2f} cp")

    def test_intermediate_activations(self):
        """Should capture intermediate activations via hooks."""
        model = load_nnue_model(NETWORK_PATH)

        result = model.forward(STARTPOS)

        # Check all intermediate activations are captured
        assert result["white_accumulator"] is not None
        assert result["black_accumulator"] is not None
        assert result["fused_accumulator"] is not None
        assert result["hidden1"] is not None
        assert result["hidden2"] is not None

        # Check shapes are reasonable
        white_acc = result["white_accumulator"]
        black_acc = result["black_accumulator"]
        fused_acc = result["fused_accumulator"]

        assert white_acc.shape == black_acc.shape
        assert fused_acc.shape[0] == white_acc.shape[0] + black_acc.shape[0]

        print(f"  White accumulator: {white_acc.shape}")
        print(f"  Black accumulator: {black_acc.shape}")
        print(f"  Fused accumulator: {fused_acc.shape}")
        print(f"  Hidden1: {result['hidden1'].shape}")
        print(f"  Hidden2: {result['hidden2'].shape}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
