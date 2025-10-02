"""Feature groups for aggregating NNUE inputs into human-sized concepts."""

import chess
from typing import List, Dict, Tuple, Set
from dataclasses import dataclass


@dataclass
class FeatureGroup:
    """A group of related features forming a chess concept."""

    key: str  # Machine-readable key (e.g., "ROOKS_ON_7TH")
    name: str  # Human-readable name (e.g., "Rooks on 7th rank")
    description: str  # Longer description


# Define standard feature groups
FEATURE_GROUPS = {
    # Rook placement
    "ROOKS_ON_7TH": FeatureGroup(
        "ROOKS_ON_7TH",
        "Rooks on 7th rank",
        "Rooks on the opponent's second rank (7th rank for white, 2nd for black)"
    ),
    "ROOKS_ON_OPEN_FILES": FeatureGroup(
        "ROOKS_ON_OPEN_FILES",
        "Rooks on open files",
        "Rooks on files with no pawns"
    ),

    # Knight placement
    "KNIGHT_OUTPOSTS": FeatureGroup(
        "KNIGHT_OUTPOSTS",
        "Knight outposts",
        "Knights on strong central squares (c5/c6, d5/d6, e5/e6, f5/f6)"
    ),
    "KNIGHTS_ON_RIM": FeatureGroup(
        "KNIGHTS_ON_RIM",
        "Knights on rim",
        "Knights on edge squares (worse positioning)"
    ),

    # Bishop placement
    "FIANCHETTO_BISHOPS": FeatureGroup(
        "FIANCHETTO_BISHOPS",
        "Fianchetto bishops",
        "Bishops on b2, g2, b7, g7 (fianchetto positions)"
    ),
    "BISHOPS_ON_LONG_DIAGONAL": FeatureGroup(
        "BISHOPS_ON_LONG_DIAGONAL",
        "Bishops on long diagonal",
        "Bishops on a1-h8 or h1-a8 diagonals"
    ),

    # Pawn structure
    "PAWN_SHIELD": FeatureGroup(
        "PAWN_SHIELD",
        "Pawn shield",
        "Pawns shielding the king (f2/g2/h2 for white, f7/g7/h7 for black)"
    ),
    "PASSED_PAWNS": FeatureGroup(
        "PASSED_PAWNS",
        "Passed pawns",
        "Pawns with no opposing pawns ahead on same or adjacent files"
    ),
    "DOUBLED_PAWNS": FeatureGroup(
        "DOUBLED_PAWNS",
        "Doubled pawns",
        "Two or more pawns of same color on same file"
    ),
    "ISOLATED_PAWNS": FeatureGroup(
        "ISOLATED_PAWNS",
        "Isolated pawns",
        "Pawns with no friendly pawns on adjacent files"
    ),

    # Central control
    "CENTRAL_PAWNS": FeatureGroup(
        "CENTRAL_PAWNS",
        "Central pawns",
        "Pawns on d4, d5, e4, e5 (central squares)"
    ),
    "PIECES_IN_CENTER": FeatureGroup(
        "PIECES_IN_CENTER",
        "Pieces controlling center",
        "Pieces on or attacking central squares (d4, d5, e4, e5)"
    ),

    # King safety
    "CASTLED_KING": FeatureGroup(
        "CASTLED_KING",
        "Castled king",
        "King on g1/g8 (kingside castle) or c1/c8 (queenside castle)"
    ),
    "EXPOSED_KING": FeatureGroup(
        "EXPOSED_KING",
        "Exposed king",
        "King in center or without pawn shield"
    ),

    # Tactical patterns
    "QUEEN_ACTIVITY": FeatureGroup(
        "QUEEN_ACTIVITY",
        "Active queen",
        "Queen on advanced or central squares"
    ),
    "BACK_RANK_PIECES": FeatureGroup(
        "BACK_RANK_PIECES",
        "Back rank pieces",
        "Major pieces on 1st/8th rank"
    ),
}


def classify_feature(
    piece_type: int,
    piece_color: bool,
    piece_square: int,
    king_square: int,
    perspective_color: bool,
    board: chess.Board,
) -> List[str]:
    """
    Classify a feature into zero or more feature groups.

    Args:
        piece_type: chess.PAWN, chess.KNIGHT, etc.
        piece_color: chess.WHITE or chess.BLACK
        piece_square: Square of the piece (0-63)
        king_square: King square for this perspective
        perspective_color: chess.WHITE or chess.BLACK (whose perspective)
        board: chess.Board for context

    Returns:
        List of feature group keys this feature belongs to
    """
    groups = []

    rank = chess.square_rank(piece_square)
    file = chess.square_file(piece_square)

    # Is this piece "ours" from the perspective?
    is_our_piece = (piece_color == perspective_color)

    # Rook on 7th rank (opponent's second rank)
    if piece_type == chess.ROOK:
        if is_our_piece:
            if (perspective_color == chess.WHITE and rank == 6) or \
               (perspective_color == chess.BLACK and rank == 1):
                groups.append("ROOKS_ON_7TH")

    # Knight outposts
    if piece_type == chess.KNIGHT and is_our_piece:
        # Central outposts: c5, c6, d5, d6, e5, e6, f5, f6
        if file in [2, 3, 4, 5] and rank in [3, 4, 5]:  # c-f files, 4-6 ranks
            groups.append("KNIGHT_OUTPOSTS")

        # Knights on rim
        if file in [0, 7] or rank in [0, 7]:
            groups.append("KNIGHTS_ON_RIM")

    # Fianchetto bishops
    if piece_type == chess.BISHOP and is_our_piece:
        if piece_square in [chess.B2, chess.G2, chess.B7, chess.G7]:
            groups.append("FIANCHETTO_BISHOPS")

        # Long diagonals
        if file == rank or file + rank == 7:
            groups.append("BISHOPS_ON_LONG_DIAGONAL")

    # Pawn shield
    if piece_type == chess.PAWN and is_our_piece:
        king_file = chess.square_file(king_square)
        king_rank = chess.square_rank(king_square)

        # Pawns near king
        if abs(file - king_file) <= 1:
            if (perspective_color == chess.WHITE and rank == 1 and king_rank <= 1) or \
               (perspective_color == chess.BLACK and rank == 6 and king_rank >= 6):
                groups.append("PAWN_SHIELD")

        # Central pawns
        if piece_square in [chess.D4, chess.D5, chess.E4, chess.E5]:
            groups.append("CENTRAL_PAWNS")

    # Pieces in center
    if is_our_piece and piece_type in [chess.KNIGHT, chess.BISHOP, chess.QUEEN]:
        if piece_square in [chess.D4, chess.D5, chess.E4, chess.E5]:
            groups.append("PIECES_IN_CENTER")

    # Queen activity
    if piece_type == chess.QUEEN and is_our_piece:
        if (perspective_color == chess.WHITE and rank >= 3) or \
           (perspective_color == chess.BLACK and rank <= 4):
            groups.append("QUEEN_ACTIVITY")

    # Back rank pieces
    if piece_type in [chess.ROOK, chess.QUEEN] and is_our_piece:
        if (perspective_color == chess.WHITE and rank == 0) or \
           (perspective_color == chess.BLACK and rank == 7):
            groups.append("BACK_RANK_PIECES")

    # Castled king
    if piece_type == chess.KING and piece_square == king_square:
        if piece_square in [chess.G1, chess.C1, chess.G8, chess.C8]:
            groups.append("CASTLED_KING")

        # Exposed king (in center)
        if file in [3, 4] and rank in [0, 7]:  # d or e file, first/last rank
            groups.append("EXPOSED_KING")

    return groups


def classify_position_features(
    fen: str,
    feature_indices: List[int],
    is_white_pov: bool,
    feature_set: str = "HalfKAv2_hm",
) -> Dict[str, List[Tuple[int, str]]]:
    """
    Classify all features in a position into feature groups.

    Args:
        fen: FEN string
        feature_indices: List of active feature indices
        is_white_pov: True if from white's perspective
        feature_set: Feature set name

    Returns:
        Dict mapping feature group keys to list of (feature_index, description) tuples
    """
    from .features import feature_index_to_description

    board = chess.Board(fen)
    king_color = chess.WHITE if is_white_pov else chess.BLACK
    king_square = board.king(king_color)

    if king_square is None:
        return {}

    # Group features
    grouped_features: Dict[str, List[Tuple[int, str]]] = {
        key: [] for key in FEATURE_GROUPS.keys()
    }

    # Classify each feature
    for feat_idx in feature_indices:
        # Get description
        desc = feature_index_to_description(
            feat_idx, feature_set, is_white_pov, king_square
        )

        # Parse the description to extract piece info
        # Format: "white knight on c3 given white king on g1"
        parts = desc.split()
        if len(parts) >= 4:
            piece_color_str = parts[0]
            piece_type_str = parts[1]
            piece_sq_str = parts[3]

            piece_color = chess.WHITE if piece_color_str == "white" else chess.BLACK

            piece_type_map = {
                "pawn": chess.PAWN,
                "knight": chess.KNIGHT,
                "bishop": chess.BISHOP,
                "rook": chess.ROOK,
                "queen": chess.QUEEN,
                "king": chess.KING,
            }
            piece_type = piece_type_map.get(piece_type_str)

            try:
                piece_square = chess.parse_square(piece_sq_str)
            except:
                continue

            if piece_type is not None:
                # Classify this feature
                groups = classify_feature(
                    piece_type,
                    piece_color,
                    piece_square,
                    king_square,
                    king_color,
                    board,
                )

                # Add to appropriate groups
                for group_key in groups:
                    if group_key in grouped_features:
                        grouped_features[group_key].append((feat_idx, desc))

    # Remove empty groups
    return {k: v for k, v in grouped_features.items() if v}


def get_feature_groups_summary(grouped_features: Dict[str, List[Tuple[int, str]]]) -> str:
    """
    Get a human-readable summary of feature groups.

    Args:
        grouped_features: Dict from classify_position_features

    Returns:
        Formatted string summary
    """
    lines = []
    lines.append("FEATURE GROUPS:")
    lines.append("")

    if not grouped_features:
        lines.append("  No features matched defined groups")
        return "\n".join(lines)

    for group_key, features in sorted(grouped_features.items()):
        group = FEATURE_GROUPS[group_key]
        lines.append(f"  {group.name} ({len(features)} features):")
        lines.append(f"    {group.description}")

        # Show first few features
        for feat_idx, desc in features[:3]:
            lines.append(f"      • {desc}")

        if len(features) > 3:
            lines.append(f"      ... and {len(features) - 3} more")

        lines.append("")

    return "\n".join(lines)
