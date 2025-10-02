"""Feature encoding for NNUE networks (HalfKP and HalfKAv2_hm)."""

import chess
from typing import List, Tuple


# HalfKP: Piece type encoding (excluding kings)
# Order: pawn, knight, bishop, rook, queen
PIECE_TO_INDEX = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}

# HalfKAv2_hm constants
NUM_SQ = 64
NUM_PT_REAL = 11  # Includes kings
NUM_PLANES_REAL = NUM_SQ * NUM_PT_REAL  # 704
NUM_INPUTS_HALFKAV2 = NUM_PLANES_REAL * NUM_SQ // 2  # 22,528

# King buckets for HalfKAv2_hm (32 buckets, only right half of board)
# fmt: off
KING_BUCKETS = [
    -1, -1, -1, -1, 31, 30, 29, 28,
    -1, -1, -1, -1, 27, 26, 25, 24,
    -1, -1, -1, -1, 23, 22, 21, 20,
    -1, -1, -1, -1, 19, 18, 17, 16,
    -1, -1, -1, -1, 15, 14, 13, 12,
    -1, -1, -1, -1, 11, 10, 9, 8,
    -1, -1, -1, -1, 7, 6, 5, 4,
    -1, -1, -1, -1, 3, 2, 1, 0
]
# fmt: on


def halfkp_index(
    king_square: int,
    piece_square: int,
    piece_type: int,
    piece_color: bool,
) -> int:
    """
    Compute HalfKP feature index.

    Formula: piece_square + (piece_type * 2 + piece_color + king_square * 10) * 64

    Args:
        king_square: Square of the king (0-63)
        piece_square: Square of the piece (0-63)
        piece_type: Piece type index (0-4: pawn, knight, bishop, rook, queen)
        piece_color: Piece color (0 = black, 1 = white)

    Returns:
        Feature index (0-40959)
    """
    p_idx = piece_type * 2 + piece_color
    return piece_square + (p_idx + king_square * 10) * 64


def fen_to_halfkp_indices(fen: str) -> Tuple[List[int], List[int]]:
    """
    Convert a FEN position to HalfKP feature indices.

    Returns two lists:
    - white_features: Features from white's perspective (relative to white king)
    - black_features: Features from black's perspective (relative to black king)

    Args:
        fen: FEN string representing the position

    Returns:
        Tuple of (white_features, black_features)
    """
    board = chess.Board(fen)

    # Find king squares
    white_king_square = board.king(chess.WHITE)
    black_king_square = board.king(chess.BLACK)

    if white_king_square is None or black_king_square is None:
        raise ValueError("Position must have both kings")

    white_features = []
    black_features = []

    # Iterate through all pieces (excluding kings)
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None or piece.piece_type == chess.KING:
            continue

        piece_type_idx = PIECE_TO_INDEX[piece.piece_type]
        piece_color = 1 if piece.color == chess.WHITE else 0

        # Feature from white's perspective
        white_idx = halfkp_index(
            white_king_square,
            square,
            piece_type_idx,
            piece_color,
        )
        white_features.append(white_idx)

        # Feature from black's perspective
        black_idx = halfkp_index(
            black_king_square,
            square,
            piece_type_idx,
            piece_color,
        )
        black_features.append(black_idx)

    return white_features, black_features


def halfkp_index_to_description(feature_idx: int) -> str:
    """
    Convert a HalfKP feature index to human-readable description.

    Args:
        feature_idx: Feature index (0-40959)

    Returns:
        Description string like "white knight on c3 given white king on g1"
    """
    # Reverse the formula: idx = piece_square + (p_idx + king_square * 10) * 64
    piece_square = feature_idx % 64
    remainder = feature_idx // 64

    king_square = remainder // 10
    p_idx = remainder % 10

    # Decode piece type and color
    piece_color = p_idx % 2  # 0 = black, 1 = white
    piece_type = p_idx // 2  # 0-4: pawn, knight, bishop, rook, queen

    piece_names = ["pawn", "knight", "bishop", "rook", "queen"]
    color_names = ["black", "white"]

    piece_name = piece_names[piece_type]
    color_name = color_names[piece_color]

    piece_square_name = chess.square_name(piece_square)
    king_square_name = chess.square_name(king_square)

    return f"{color_name} {piece_name} on {piece_square_name} given king on {king_square_name}"


# ============================================================================
# HalfKAv2_hm encoding
# ============================================================================


def orient(is_white_pov: bool, sq: int, ksq: int) -> int:
    """
    Orient square based on king position and perspective.

    HalfKAv2_hm uses horizontal mirroring based on king file.

    Args:
        is_white_pov: True if white's perspective
        sq: Square to orient
        ksq: King square (not oriented)

    Returns:
        Oriented square
    """
    kfile = ksq % 8
    return (7 * (kfile < 4)) ^ (56 * (not is_white_pov)) ^ sq


def halfkav2_hm_index(is_white_pov: bool, king_sq: int, sq: int, piece: chess.Piece) -> int:
    """
    Compute HalfKAv2_hm feature index.

    HalfKAv2_hm includes kings and uses king buckets for efficiency.

    Args:
        is_white_pov: True if computing from white's perspective
        king_sq: King square for this perspective
        sq: Piece square
        piece: Chess piece

    Returns:
        Feature index (0-22527)
    """
    # Piece index: (piece_type - 1) * 2 + (color != pov)
    # piece_type is 1-6 (pawn, knight, bishop, rook, queen, king)
    p_idx = (piece.piece_type - 1) * 2 + (piece.color != is_white_pov)

    # King pieces have p_idx=11, but we reduce to 10
    if p_idx == 11:
        p_idx = 10

    # Orient king square
    o_ksq = orient(is_white_pov, king_sq, king_sq)

    # Compute index
    return (
        orient(is_white_pov, sq, king_sq)
        + p_idx * NUM_SQ
        + KING_BUCKETS[o_ksq] * NUM_PLANES_REAL
    )


def fen_to_halfkav2_hm_indices(fen: str) -> Tuple[List[int], List[int]]:
    """
    Convert a FEN position to HalfKAv2_hm feature indices.

    Returns two lists:
    - white_features: Features from white's perspective
    - black_features: Features from black's perspective

    Args:
        fen: FEN string representing the position

    Returns:
        Tuple of (white_features, black_features)
    """
    board = chess.Board(fen)

    # Find king squares
    white_king_square = board.king(chess.WHITE)
    black_king_square = board.king(chess.BLACK)

    if white_king_square is None or black_king_square is None:
        raise ValueError("Position must have both kings")

    white_features = []
    black_features = []

    # Iterate through ALL pieces (including kings for HalfKA)
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue

        # Feature from white's perspective
        white_idx = halfkav2_hm_index(True, white_king_square, square, piece)
        white_features.append(white_idx)

        # Feature from black's perspective
        black_idx = halfkav2_hm_index(False, black_king_square, square, piece)
        black_features.append(black_idx)

    return white_features, black_features


def halfkav2_hm_index_to_description(feature_idx: int, is_white_pov: bool, king_sq: int) -> str:
    """
    Convert a HalfKAv2_hm feature index to human-readable description.

    Args:
        feature_idx: Feature index (0-22527)
        is_white_pov: True if from white's perspective
        king_sq: King square for this perspective (0-63)

    Returns:
        Description string like "white knight on c3 given white king on g1"
    """
    # Reverse the formula: idx = orient(sq) + p_idx * 64 + bucket * 704
    o_ksq = orient(is_white_pov, king_sq, king_sq)
    bucket = KING_BUCKETS[o_ksq]

    # Extract components
    bucket_offset = bucket * NUM_PLANES_REAL  # 704 per bucket
    idx_in_bucket = feature_idx - bucket_offset

    p_idx = idx_in_bucket // NUM_SQ  # Which piece type
    oriented_sq = idx_in_bucket % NUM_SQ  # Oriented square

    # Un-orient the square
    # The orient function: (7 * (kfile < 4)) ^ (56 * (not is_white_pov)) ^ sq
    kfile = king_sq % 8
    sq = oriented_sq ^ (7 * (kfile < 4)) ^ (56 * (not is_white_pov))

    # Decode piece type and color
    # p_idx = (piece.piece_type - 1) * 2 + (piece.color != is_white_pov)
    # piece_type is 1-6 (PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING)

    if p_idx == 10:
        # King (enemy king from this perspective)
        piece_type_idx = 6  # KING
        piece_is_same_color = False  # Enemy king
    else:
        piece_type_idx = (p_idx // 2) + 1  # 1-6
        piece_is_same_color = (p_idx % 2) == 0  # If even, same color as POV

    piece_names = ["", "pawn", "knight", "bishop", "rook", "queen", "king"]
    piece_name = piece_names[piece_type_idx]

    # Determine actual piece color
    if is_white_pov:
        piece_color = "white" if piece_is_same_color else "black"
        king_color = "white"
    else:
        piece_color = "black" if piece_is_same_color else "white"
        king_color = "black"

    sq_name = chess.square_name(sq)
    king_sq_name = chess.square_name(king_sq)

    return f"{piece_color} {piece_name} on {sq_name} given {king_color} king on {king_sq_name}"


def feature_index_to_description(
    feature_idx: int,
    feature_set: str,
    is_white_pov: bool = True,
    king_sq: int = 0,
) -> str:
    """
    Convert a feature index to human-readable description.

    Args:
        feature_idx: Feature index
        feature_set: "HalfKP" or "HalfKAv2_hm"
        is_white_pov: True if from white's perspective (for HalfKAv2_hm)
        king_sq: King square (for HalfKAv2_hm)

    Returns:
        Description string
    """
    if feature_set == "HalfKP":
        return halfkp_index_to_description(feature_idx)
    elif feature_set in ["HalfKAv2_hm", "HalfKA", "HalfKAv2"]:
        return halfkav2_hm_index_to_description(feature_idx, is_white_pov, king_sq)
    else:
        raise ValueError(f"Unsupported feature set: {feature_set}")


def fen_to_features(fen: str, feature_set: str = "HalfKP") -> Tuple[List[int], List[int]]:
    """
    Convert FEN to feature indices using specified feature set.

    Args:
        fen: FEN string
        feature_set: "HalfKP" or "HalfKAv2_hm"

    Returns:
        Tuple of (white_features, black_features)
    """
    if feature_set == "HalfKP":
        return fen_to_halfkp_indices(fen)
    elif feature_set in ["HalfKAv2_hm", "HalfKA", "HalfKAv2"]:
        return fen_to_halfkav2_hm_indices(fen)
    else:
        raise ValueError(f"Unsupported feature set: {feature_set}")
