#!/usr/bin/env python3
"""Demo script showcasing feature contribution analysis (Step 4)."""

import sys
sys.path.insert(0, "src")

from nnue_explainer.loader import load_nnue_model
from nnue_explainer.contributions import ContributionCalculator


def main():
    print("=" * 70)
    print("NNUE Explainer - Step 4 Demo: Feature Contributions")
    print("=" * 70)

    # Load NNUE network
    print("\n1. Loading NNUE network...")
    model = load_nnue_model("networks/nn-37f18f62d772.nnue")
    print("   ✓ Network loaded\n")

    # Create contribution calculator
    calculator = ContributionCalculator(model)

    # Demo positions
    positions = [
        ("Starting position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("Rook on 7th rank", "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("Knight outpost", "rnbqkb1r/pppppppp/5n2/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1"),
        ("Tactical position", "r1bq1b1r/pppp1ppp/2n2n2/4N3/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 0 1"),
    ]

    for desc, fen in positions:
        print("=" * 70)
        print(f"POSITION: {desc}")
        print("=" * 70)
        print()

        # Show formatted contributions
        output = calculator.format_contributions(
            fen,
            show_features=True,
            show_groups=True,
            top_n=5,
        )
        print(output)
        print()

    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS: Rook on 7th Rank")
    print("=" * 70)
    print()

    fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    # Get detailed feature contributions
    feature_contribs = calculator.compute_feature_contributions(fen, top_n=10)

    print("Individual Feature Contributions (White):")
    print()
    for i, fc in enumerate(feature_contribs["white"][:10], 1):
        print(f"{i:2d}. {fc.contribution_cp:+7.4f} cp: {fc.description}")
        print(f"    Weight value: {fc.weight_value:+8.5f}")
        print()

    # Get group contributions
    group_contribs = calculator.compute_group_contributions(fen, top_n=10)

    print("\n" + "=" * 70)
    print("Feature Group Contributions (White):")
    print("=" * 70)
    print()

    for i, gc in enumerate(group_contribs["white"], 1):
        print(f"{i}. {gc.group_name}: {gc.contribution_cp:+.4f} cp ({gc.feature_count} features)")
        print(f"   Top contributing features:")
        for fc in gc.top_features[:3]:
            print(f"     • {fc.contribution_cp:+.4f} cp: {fc.description}")
        print()

    print("=" * 70)
    print("Demo complete! ✓")
    print("=" * 70)
    print("\nStep 4 (Compute Contributions) is COMPLETE.")
    print("\nKey achievements:")
    print("  ✓ Calculate feature-level contributions to evaluation")
    print("  ✓ Aggregate contributions by feature groups")
    print("  ✓ Identify top +/- contributors with centipawn values")
    print("  ✓ Show which features push eval up/down")
    print("\nNote: Current implementation uses first-order linear approximation.")
    print("      For more accuracy, Step 5 will add causal verification (SCD).")
    print("=" * 70)


if __name__ == "__main__":
    main()
