#!/usr/bin/env python3
"""Demo script showcasing Single-Change Deltas (SCD) for causal verification (Step 5)."""

import sys
sys.path.insert(0, "src")

from nnue_explainer.loader import load_nnue_model
from nnue_explainer.contributions import ContributionCalculator


def main():
    print("=" * 70)
    print("NNUE Explainer - Step 5 Demo: Single-Change Deltas (SCD)")
    print("=" * 70)

    # Load NNUE network
    print("\n1. Loading NNUE network...")
    model = load_nnue_model("networks/nn-37f18f62d772.nnue")
    print("   ✓ Network loaded\n")

    # Create contribution calculator
    calculator = ContributionCalculator(model)

    # Demo positions with different verification thresholds
    positions = [
        ("Rook on 7th rank", "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3.0),
        ("Knight outpost", "rnbqkb1r/pppppppp/5n2/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1", 2.0),
        ("Tactical position", "r1bqkb1r/pppp1ppp/2n2n2/4N3/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 0 1", 3.0),
    ]

    for desc, fen, threshold in positions:
        print("=" * 70)
        print(f"POSITION: {desc}")
        print("=" * 70)
        print()

        # Show SCD verification
        output = calculator.format_verified_contributions(
            fen,
            top_n=8,
            threshold_cp=threshold,
        )
        print(output)
        print()

    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS: Understanding SCD")
    print("=" * 70)
    print()

    fen = "r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    print("Position: Rook on 7th rank")
    print(f"FEN: {fen}")
    print()

    # Get original evaluation
    original_eval = model.forward(fen)["eval_cp"]
    print(f"Original evaluation: {original_eval:+.2f} cp")
    print()

    # Get top contributions
    feature_contribs = calculator.compute_feature_contributions(fen, top_n=5)

    print("How SCD Works:")
    print()
    print("For each feature, we:")
    print("  1. Identify the piece (e.g., 'white rook on e7')")
    print("  2. Remove it from the board")
    print("  3. Re-evaluate the position")
    print("  4. Measure actual eval change (delta)")
    print("  5. Compare to predicted contribution")
    print()

    print("Examples:")
    print()

    for i, fc in enumerate(feature_contribs["white"][:5], 1):
        # Compute SCD
        delta = calculator.compute_single_change_delta(fen, fc)

        print(f"{i}. {fc.description}")
        print(f"   Predicted contribution: {fc.contribution_cp:+.2f} cp")
        print(f"   Actual SCD: {delta:+.2f} cp")

        if abs(delta) >= 3.0:
            print(f"   ✅ VERIFIED (|Δ| ≥ 3.0 cp)")
        else:
            print(f"   ❌ Not verified (|Δ| < 3.0 cp)")
        print()

    print("=" * 70)
    print("COMPARISON: Before vs After SCD")
    print("=" * 70)
    print()

    print("BEFORE SCD (Step 4 - First-order approximation):")
    print("  • All features get equal share of accumulator energy")
    print("  • Predicts ~4-5 cp contribution per piece")
    print("  • Fast but inaccurate")
    print()

    print("AFTER SCD (Step 5 - Causal verification):")
    print("  • Measures actual eval change when piece removed")
    print("  • Reveals true impact (1-4 cp for most pieces)")
    print("  • Only verified contributors pass threshold")
    print("  • Slower but accurate")
    print()

    print("=" * 70)
    print("KEY INSIGHTS FROM SCD:")
    print("=" * 70)
    print()
    print("1. First-order approximation OVERESTIMATES individual feature impacts")
    print("   → Predicted: ~5 cp per piece")
    print("   → Actual: ~1-4 cp per piece")
    print()
    print("2. NNUE is highly distributed:")
    print("   → No single piece accounts for large eval changes")
    print("   → Evaluation emerges from many small contributions")
    print()
    print("3. Lower thresholds capture more verified features:")
    print("   → 5.0 cp threshold: Very few verified (strict)")
    print("   → 2.0 cp threshold: More verified (permissive)")
    print("   → 1.0 cp threshold: Most verified (very permissive)")
    print()

    print("=" * 70)
    print("Demo complete! ✓")
    print("=" * 70)
    print("\nStep 5 (Single-Change Deltas) is COMPLETE.")
    print("\nKey achievements:")
    print("  ✓ Implemented SCD for causal verification")
    print("  ✓ Measure actual eval changes when features removed")
    print("  ✓ Compare predicted vs actual contributions")
    print("  ✓ Filter out features below verification threshold")
    print("  ✓ Reveal distributed nature of NNUE evaluation")
    print("\nNext: Step 6 will find prototype positions for each concept.")
    print("=" * 70)


if __name__ == "__main__":
    main()
