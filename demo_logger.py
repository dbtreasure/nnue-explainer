#!/usr/bin/env python3
"""Demo script showcasing NNUE logger functionality."""

import sys
sys.path.insert(0, "src")

from nnue_explainer.loader import load_nnue_model
from nnue_explainer.logger import NNUELogger, quick_log


def main():
    print("=" * 70)
    print("NNUE Explainer - Step 2 Demo: Position Logger")
    print("=" * 70)

    # Load NNUE network
    print("\n1. Loading NNUE network...")
    model = load_nnue_model("networks/nn-37f18f62d772.nnue")
    print("   ✓ Network loaded\n")

    # Create logger
    logger = NNUELogger(model)

    # Demo 1: Log single position (text format)
    print("=" * 70)
    print("DEMO 1: Log single position (text format)")
    print("=" * 70)
    print()

    startpos = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    text_output = logger.log_position(
        startpos,
        description="Starting position",
        output_format="text",
    )
    print(text_output)

    # Demo 2: Log single position (JSON format)
    print("\n" + "=" * 70)
    print("DEMO 2: Log single position (JSON format)")
    print("=" * 70)
    print()

    json_output = logger.log_position(
        startpos,
        description="Starting position",
        output_format="json",
    )
    print(json_output[:500] + "...")  # Show first 500 chars

    # Demo 3: Log multiple positions
    print("\n" + "=" * 70)
    print("DEMO 3: Log multiple positions to file")
    print("=" * 70)
    print()

    positions = [
        ("Starting position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("After 1. e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
        ("After 1. e4 e5", "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"),
        ("After 1. e4 e5 2. Nf3", "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"),
    ]

    logs = logger.log_positions(
        positions,
        output_file="opening_positions.json",
        output_format="json",
    )

    print(f"   ✓ Logged {len(logs)} positions")
    evals = [f"{log['eval_cp']:+.2f}" for log in logs]
    print(f"   ✓ Evaluations: {evals}")
    print()

    # Demo 4: Compare positions
    print("=" * 70)
    print("DEMO 4: Compare two positions")
    print("=" * 70)
    print()

    fen1 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    fen2 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"

    comparison = logger.compare_positions(
        fen1, fen2,
        desc1="Starting position",
        desc2="After 1. e4 e5",
    )
    print(comparison)

    # Demo 5: Quick log helper
    print("\n" + "=" * 70)
    print("DEMO 5: Quick log helper")
    print("=" * 70)
    print()

    scholars_mate = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
    quick_log(model, scholars_mate, "Scholar's mate position")

    print("\n" + "=" * 70)
    print("Demo complete! ✓")
    print("=" * 70)
    print("\nStep 2 (Build position logger) is COMPLETE.")
    print("\nLogger features:")
    print("  ✓ Text format for human reading")
    print("  ✓ JSON format for programmatic analysis")
    print("  ✓ Batch logging to files")
    print("  ✓ Position comparison")
    print("  ✓ CLI tool (scripts/log_position.py)")
    print("=" * 70)


if __name__ == "__main__":
    main()
