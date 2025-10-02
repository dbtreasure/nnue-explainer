#!/usr/bin/env python3
"""Demo script showcasing NNUE forward pass with full instrumentation."""

import sys
sys.path.insert(0, "src")

from nnue_explainer.loader import load_nnue_model
import json


def main():
    print("=" * 70)
    print("NNUE Explainer - Step 1 Demo: Instrumented Forward Pass")
    print("=" * 70)

    # Load NNUE network
    print("\n1. Loading NNUE network...")
    model = load_nnue_model("networks/nn-37f18f62d772.nnue")
    print(f"   ✓ Network loaded successfully")
    print(f"   ✓ Feature set: {model.metadata['feature_set']}")
    print(f"   ✓ L1 size: {model.metadata['l1_size']}")

    # Test positions
    positions = [
        ("Starting position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("After e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
        ("After e4 e5", "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"),
        ("Scholar's mate position", "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"),
    ]

    print("\n2. Running forward pass on test positions...\n")

    for desc, fen in positions:
        print(f"   Position: {desc}")
        print(f"   FEN: {fen}")

        # Run forward pass
        result = model.forward(fen)

        # Display results
        print(f"   → Evaluation: {result['eval_cp']:+.2f} cp")
        print(f"   → Active features (white): {len(result['active_features']['white'])}")
        print(f"   → Active features (black): {len(result['active_features']['black'])}")
        print(f"   → White accumulator: shape {result['white_accumulator'].shape}, "
              f"range [{result['white_accumulator'].min():.2f}, {result['white_accumulator'].max():.2f}]")
        print(f"   → Black accumulator: shape {result['black_accumulator'].shape}, "
              f"range [{result['black_accumulator'].min():.2f}, {result['black_accumulator'].max():.2f}]")
        print(f"   → Fused accumulator: shape {result['fused_accumulator'].shape}")
        print(f"   → Hidden layer 1: shape {result['hidden1'].shape}, "
              f"range [{result['hidden1'].min():.2f}, {result['hidden1'].max():.2f}]")
        print(f"   → Hidden layer 2: shape {result['hidden2'].shape}, "
              f"range [{result['hidden2'].min():.2f}, {result['hidden2'].max():.2f}]")
        print()

    print("3. Detailed inspection of starting position...\n")
    result = model.forward(positions[0][1])

    # Show first few active features
    print("   First 5 white active features:")
    for i, feat_idx in enumerate(result['active_features']['white'][:5]):
        print(f"      [{i}] Feature index {feat_idx}")

    print("\n   First 10 white accumulator values:")
    for i, val in enumerate(result['white_accumulator'][:10]):
        print(f"      [{i}] {val:.4f}")

    print("\n   Hidden layer 1 (all values):")
    print(f"      {result['hidden1']}")

    print("\n   Hidden layer 2 (all values):")
    print(f"      {result['hidden2']}")

    print("\n" + "=" * 70)
    print("Demo complete! ✓")
    print("=" * 70)
    print("\nStep 1 (Instrument NNUE forward pass) is COMPLETE.")
    print("All intermediate activations are successfully extracted.")
    print("\nNext: Step 2 - Build a logger for position analysis")
    print("=" * 70)


if __name__ == "__main__":
    main()
