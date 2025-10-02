"""Generate baseline positions with Stockfish evaluations."""

import chess
import chess.engine
import json
from pathlib import Path


def generate_baseline_positions(
    num_positions: int = 100,
    stockfish_path: str = "stockfish",
    depth: int = 1,
    output_file: str = "baseline_positions.json",
):
    """
    Generate diverse chess positions with Stockfish evaluations.

    Args:
        num_positions: Number of positions to generate
        stockfish_path: Path to Stockfish binary
        depth: Search depth for Stockfish
        output_file: Output JSON file path
    """
    # Open Stockfish engine
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)

    positions = []

    # Starting position
    board = chess.Board()
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    cp_score = info["score"].white().score(mate_score=10000)

    positions.append({
        "fen": board.fen(),
        "description": "Starting position",
        "stockfish_eval_cp": cp_score,
    })

    # Generate positions by playing random moves from start
    print(f"Generating {num_positions} positions...")

    for i in range(1, num_positions):
        # Reset board periodically
        if i % 20 == 0:
            board = chess.Board()

        # Make a random legal move (weighted by Stockfish evaluation)
        legal_moves = list(board.legal_moves)

        if not legal_moves:
            # Game over, reset
            board = chess.Board()
            legal_moves = list(board.legal_moves)

        # Pick a random move (could improve with Stockfish multi-PV)
        import random
        move = random.choice(legal_moves)
        board.push(move)

        # Get Stockfish evaluation
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
        cp_score = info["score"].white().score(mate_score=10000)

        positions.append({
            "fen": board.fen(),
            "description": f"Position after {board.fullmove_number} moves",
            "stockfish_eval_cp": cp_score,
        })

        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{num_positions} positions")

    engine.quit()

    # Save to JSON
    output_path = Path(output_file)
    with open(output_path, "w") as f:
        json.dump(positions, f, indent=2)

    print(f"\nSaved {len(positions)} positions to {output_path}")
    print(f"Stockfish depth: {depth}")

    return positions


if __name__ == "__main__":
    generate_baseline_positions(
        num_positions=100,
        stockfish_path="stockfish",
        depth=1,
        output_file="baseline_positions.json",
    )
