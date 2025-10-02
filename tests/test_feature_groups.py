"""Test feature descriptions and grouping."""

import pytest
import chess
from nnue_explainer.features import (
    fen_to_features,
    feature_index_to_description,
    halfkav2_hm_index,
)
from nnue_explainer.feature_groups import (
    classify_position_features,
    get_feature_groups_summary,
    FEATURE_GROUPS,
)


STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class TestFeatureDescriptions:
    """Test feature index to description conversion."""

    def test_feature_description_startpos(self):
        """Should generate descriptions for starting position features."""
        white_features, black_features = fen_to_features(STARTPOS, "HalfKAv2_hm")

        board = chess.Board(STARTPOS)
        white_king_sq = board.king(chess.WHITE)

        # Get description for first white feature
        desc = feature_index_to_description(
            white_features[0],
            "HalfKAv2_hm",
            is_white_pov=True,
            king_sq=white_king_sq,
        )

        # Should be a valid description
        assert isinstance(desc, str)
        assert "on" in desc
        assert "given" in desc
        assert "king" in desc

        print(f"  First feature: {desc}")

    def test_feature_description_roundtrip(self):
        """Should correctly encode and decode features."""
        board = chess.Board(STARTPOS)

        # Create a specific feature: white knight on b1 with white king on e1
        king_sq = chess.E1
        piece_sq = chess.B1
        piece = chess.Piece(chess.KNIGHT, chess.WHITE)

        # Encode
        feat_idx = halfkav2_hm_index(True, king_sq, piece_sq, piece)

        # Decode
        desc = feature_index_to_description(
            feat_idx,
            "HalfKAv2_hm",
            is_white_pov=True,
            king_sq=king_sq,
        )

        print(f"  Feature index: {feat_idx}")
        print(f"  Description: {desc}")

        assert "knight" in desc.lower()
        assert "b1" in desc.lower()
        assert "white" in desc.lower()

    def test_all_startpos_features_decodable(self):
        """All starting position features should be decodable."""
        board = chess.Board(STARTPOS)
        white_features, black_features = fen_to_features(STARTPOS, "HalfKAv2_hm")

        white_king_sq = board.king(chess.WHITE)
        black_king_sq = board.king(chess.BLACK)

        # Decode all white features
        for feat_idx in white_features:
            desc = feature_index_to_description(
                feat_idx, "HalfKAv2_hm", True, white_king_sq
            )
            assert len(desc) > 0
            assert "king" in desc.lower()

        # Decode all black features
        for feat_idx in black_features:
            desc = feature_index_to_description(
                feat_idx, "HalfKAv2_hm", False, black_king_sq
            )
            assert len(desc) > 0
            assert "king" in desc.lower()

        print(f"  Successfully decoded {len(white_features)} white features")
        print(f"  Successfully decoded {len(black_features)} black features")


class TestFeatureGroups:
    """Test feature grouping and classification."""

    def test_feature_groups_defined(self):
        """Should have standard feature groups defined."""
        assert "ROOKS_ON_7TH" in FEATURE_GROUPS
        assert "KNIGHT_OUTPOSTS" in FEATURE_GROUPS
        assert "PAWN_SHIELD" in FEATURE_GROUPS
        assert "CENTRAL_PAWNS" in FEATURE_GROUPS

        # Check structure
        group = FEATURE_GROUPS["ROOKS_ON_7TH"]
        assert group.key == "ROOKS_ON_7TH"
        assert len(group.name) > 0
        assert len(group.description) > 0

    def test_classify_startpos(self):
        """Should classify starting position features."""
        white_features, _ = fen_to_features(STARTPOS, "HalfKAv2_hm")

        grouped = classify_position_features(
            STARTPOS,
            white_features,
            is_white_pov=True,
            feature_set="HalfKAv2_hm",
        )

        # Should find some groups
        assert isinstance(grouped, dict)

        # Starting position should have back rank pieces
        assert "BACK_RANK_PIECES" in grouped

        print(f"  Found {len(grouped)} feature groups")
        for group_key, features in grouped.items():
            print(f"    {group_key}: {len(features)} features")

    def test_classify_position_with_outpost(self):
        """Should detect knight outpost."""
        # Position with white knight on e5
        fen = "rnbqkb1r/pppppppp/8/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1"

        white_features, _ = fen_to_features(fen, "HalfKAv2_hm")

        grouped = classify_position_features(
            fen,
            white_features,
            is_white_pov=True,
            feature_set="HalfKAv2_hm",
        )

        # Should detect the outpost
        assert "KNIGHT_OUTPOSTS" in grouped
        assert len(grouped["KNIGHT_OUTPOSTS"]) > 0

        print(f"  Detected knight outpost:")
        for _, desc in grouped["KNIGHT_OUTPOSTS"]:
            print(f"    {desc}")

    def test_classify_position_with_rook_on_7th(self):
        """Should detect rook on 7th rank."""
        # Position with white rook on e7
        fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

        white_features, _ = fen_to_features(fen, "HalfKAv2_hm")

        grouped = classify_position_features(
            fen,
            white_features,
            is_white_pov=True,
            feature_set="HalfKAv2_hm",
        )

        # Should detect rook on 7th
        assert "ROOKS_ON_7TH" in grouped
        assert len(grouped["ROOKS_ON_7TH"]) > 0

        print(f"  Detected rook on 7th:")
        for _, desc in grouped["ROOKS_ON_7TH"]:
            print(f"    {desc}")

    def test_get_summary(self):
        """Should generate summary of feature groups."""
        white_features, _ = fen_to_features(STARTPOS, "HalfKAv2_hm")

        grouped = classify_position_features(
            STARTPOS,
            white_features,
            is_white_pov=True,
            feature_set="HalfKAv2_hm",
        )

        summary = get_feature_groups_summary(grouped)

        assert isinstance(summary, str)
        assert "FEATURE GROUPS" in summary
        assert len(summary) > 0

        print("\n" + summary)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
