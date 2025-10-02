#!/usr/bin/env python3
"""Demo script showcasing feature descriptions and grouping (Step 3)."""

import sys
sys.path.insert(0, "src")

from nnue_explainer.loader import load_nnue_model
from nnue_explainer.logger import NNUELogger


def main():
    print("=" * 70)
    print("NNUE Explainer - Step 3 Demo: Feature Descriptions & Groups")
    print("=" * 70)

    # Load NNUE network
    print("\n1. Loading NNUE network...")
    model = load_nnue_model("networks/nn-37f18f62d772.nnue")
    print("   ✓ Network loaded\n")

    # Create logger
    logger = NNUELogger(model)

    # Demo positions with interesting feature groups
    positions = [
        ("Starting position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("Knight on outpost (e5)", "rnbqkb1r/pppppppp/5n2/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1"),
        ("Rook on 7th rank", "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("Fianchetto bishop", "rnbqk1nr/ppppppbp/6p1/8/8/5NP1/PPPPPPBP/RNBQK2R w KQkq - 0 1"),
    ]

    for desc, fen in positions:
        print("=" * 70)
        print(f"POSITION: {desc}")
        print("=" * 70)
        print(f"FEN: {fen}\n")

        # Log with descriptions and groups
        result = logger.log_position(
            fen,
            description=desc,
            output_format="dict",
            include_descriptions=True,
            include_groups=True,
        )

        print(f"Evaluation: {result['eval_cp']:+.2f} cp")
        print(f"Active features: {result['active_features']['count_white']} (white), "
              f"{result['active_features']['count_black']} (black)")
        print()

        # Show feature groups
        white_groups = result['feature_groups']['white']
        if white_groups:
            print("White Feature Groups:")
            from nnue_explainer.feature_groups import FEATURE_GROUPS
            for group_key, features in sorted(white_groups.items()):
                if features:
                    group_info = FEATURE_GROUPS[group_key]
                    print(f"\n  {group_info.name} ({len(features)} features):")
                    print(f"    {group_info.description}")
                    for idx, feature_desc in features[:3]:
                        print(f"      • {feature_desc}")
                    if len(features) > 3:
                        print(f"      ... and {len(features) - 3} more")
        else:
            print("  No feature groups detected")

        print()

    # Show detailed text format for one position
    print("\n" + "=" * 70)
    print("DETAILED TEXT FORMAT (with descriptions and groups)")
    print("=" * 70)
    print()

    detailed_position = (
        "Position with multiple tactical themes",
        "r1bq1b1r/pppp1ppp/2n2n2/4N3/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 0 1"
    )

    text_output = logger.log_position(
        detailed_position[1],
        description=detailed_position[0],
        output_format="text",
        include_descriptions=True,
        include_groups=True,
    )

    print(text_output)

    print("\n" + "=" * 70)
    print("Demo complete! ✓")
    print("=" * 70)
    print("\nStep 3 (Feature Descriptions & Groups) is COMPLETE.")
    print("\nKey achievements:")
    print("  ✓ Decode feature indices to human-readable descriptions")
    print("  ✓ Classify features into tactical/positional groups")
    print("  ✓ Detect rooks on 7th, knight outposts, pawn shields, etc.")
    print("  ✓ Aggregate raw inputs into human-sized concepts")
    print("\nNext: Step 4 - Compute per-position contributions (which features")
    print("      pushed the eval up/down)")
    print("=" * 70)


if __name__ == "__main__":
    main()
