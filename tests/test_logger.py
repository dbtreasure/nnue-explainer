"""Test NNUE logger functionality."""

import pytest
import json
from pathlib import Path
from nnue_explainer.loader import load_nnue_model
from nnue_explainer.logger import NNUELogger, quick_log


NETWORK_PATH = Path(__file__).parent.parent / "networks" / "nn-37f18f62d772.nnue"
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.mark.skipif(not NETWORK_PATH.exists(), reason="Network file not available")
class TestLogger:
    """Test NNUE logger functionality."""

    def test_logger_initialization(self):
        """Should initialize logger with model."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        assert logger.model is model

    def test_log_position_dict_format(self):
        """Should log position in dict format."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        result = logger.log_position(STARTPOS, description="Test", output_format="dict")

        # Check structure
        assert isinstance(result, dict)
        assert "fen" in result
        assert "description" in result
        assert "eval_cp" in result
        assert "active_features" in result
        assert "accumulators" in result
        assert "hidden_layers" in result
        assert "metadata" in result

        # Check values
        assert result["fen"] == STARTPOS
        assert result["description"] == "Test"
        assert isinstance(result["eval_cp"], float)
        assert isinstance(result["active_features"]["white"], list)
        assert isinstance(result["active_features"]["black"], list)

    def test_log_position_json_format(self):
        """Should log position in JSON format."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        result = logger.log_position(STARTPOS, output_format="json")

        # Check it's valid JSON
        assert isinstance(result, str)
        parsed = json.loads(result)
        assert "fen" in parsed
        assert "eval_cp" in parsed

    def test_log_position_text_format(self):
        """Should log position in text format."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        result = logger.log_position(STARTPOS, description="Test", output_format="text")

        # Check it's a string with expected content
        assert isinstance(result, str)
        assert "NNUE FORWARD PASS ANALYSIS" in result
        assert "Test" in result
        assert STARTPOS in result
        assert "Active Features" in result
        assert "Accumulators" in result
        assert "Hidden Layers" in result

    def test_log_multiple_positions(self):
        """Should log multiple positions."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        positions = [
            ("Startpos", STARTPOS),
            ("After e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
        ]

        logs = logger.log_positions(positions)

        assert len(logs) == 2
        assert logs[0]["description"] == "Startpos"
        assert logs[1]["description"] == "After e4"
        assert logs[0]["fen"] == STARTPOS

    def test_log_positions_to_file(self, tmp_path):
        """Should log positions to file."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        positions = [
            ("Test1", STARTPOS),
            ("Test2", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
        ]

        output_file = tmp_path / "test_output.json"
        logs = logger.log_positions(positions, output_file=output_file)

        # Check file was created
        assert output_file.exists()

        # Check file contents
        with open(output_file) as f:
            loaded = json.load(f)

        assert len(loaded) == 2
        assert loaded[0]["description"] == "Test1"

    def test_compare_positions(self):
        """Should compare two positions."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        fen1 = STARTPOS
        fen2 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"

        result = logger.compare_positions(fen1, fen2, "Pos1", "Pos2")

        # Check output
        assert isinstance(result, str)
        assert "POSITION COMPARISON" in result
        assert "Pos1" in result
        assert "Pos2" in result
        assert "EVALUATIONS" in result
        assert "ACTIVE FEATURES" in result
        assert "ACCUMULATOR STATISTICS" in result

    def test_quick_log_helper(self, capsys):
        """Quick log helper should print to stdout."""
        model = load_nnue_model(NETWORK_PATH)

        quick_log(model, STARTPOS, "Test position")

        captured = capsys.readouterr()
        assert "Test position" in captured.out
        assert STARTPOS in captured.out

    def test_invalid_format_raises(self):
        """Should raise error for invalid format."""
        model = load_nnue_model(NETWORK_PATH)
        logger = NNUELogger(model)

        with pytest.raises(ValueError, match="Unknown format"):
            logger.log_position(STARTPOS, output_format="invalid")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
