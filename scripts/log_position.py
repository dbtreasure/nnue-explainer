#!/usr/bin/env python3
"""CLI tool to log NNUE forward pass for any FEN position."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nnue_explainer.loader import load_nnue_model
from nnue_explainer.logger import NNUELogger


def main():
    parser = argparse.ArgumentParser(
        description="Log NNUE forward pass for chess positions"
    )
    parser.add_argument(
        "fen",
        nargs="?",
        default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        help="FEN string (default: starting position)",
    )
    parser.add_argument(
        "-n", "--network",
        default="networks/nn-37f18f62d772.nnue",
        help="Path to NNUE network file",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output file (if not specified, prints to stdout)",
    )
    parser.add_argument(
        "-f", "--format",
        choices=["text", "json"],
        default="text",
        help="Output format",
    )
    parser.add_argument(
        "-d", "--description",
        help="Position description",
    )

    args = parser.parse_args()

    # Load model
    print(f"Loading NNUE network from {args.network}...", file=sys.stderr)
    model = load_nnue_model(args.network)
    print(f"Network loaded successfully\n", file=sys.stderr)

    # Create logger
    logger = NNUELogger(model)

    # Log position
    result = logger.log_position(
        args.fen,
        description=args.description,
        output_format=args.format,
    )

    # Output
    if args.output:
        with open(args.output, "w") as f:
            f.write(result)
        print(f"Logged to {args.output}", file=sys.stderr)
    else:
        print(result)


if __name__ == "__main__":
    main()
