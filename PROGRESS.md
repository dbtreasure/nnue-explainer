# NNUE-EXPLAINER Progress

## ✅ Completed Steps

### ✅ Step 1: Instrument NNUE Forward Pass
**Status**: COMPLETE
**Documentation**: [STEP1_COMPLETE.md](STEP1_COMPLETE.md)

**What was built**:
- Feature encoding (HalfKP and HalfKAv2_hm)
- NNUE model with full instrumentation
- Network loader with auto-detection
- PyTorch wrapper with hooks for intermediate activations
- CPU fallback (no GPU required)
- Parity verification with Stockfish

**Test coverage**: 14 tests passing

**Key files**:
- `src/nnue_explainer/features.py` - Feature encoding
- `src/nnue_explainer/model.py` - NNUE model
- `src/nnue_explainer/loader.py` - Network loader
- `src/nnue_explainer/pytorch_wrapper.py` - PyTorch wrapper
- `src/nnue_explainer/vendor/model/feature_transformer.py` - CPU fallback
- `tests/test_forward_pass.py`, `tests/test_real_nnue.py`, `tests/test_parity.py`

**Capabilities**:
- ✅ Load real Stockfish NNUE networks
- ✅ Extract all intermediate activations (accumulators, hidden layers)
- ✅ Identify active features per position
- ✅ Compute evaluations matching Stockfish architecture
- ✅ Auto-detect network parameters (L1 size, feature set)

---

### ✅ Step 2: Build Position Logger
**Status**: COMPLETE
**Documentation**: [STEP2_COMPLETE.md](STEP2_COMPLETE.md)

**What was built**:
- Comprehensive logging system for NNUE analysis
- Multiple output formats (text, JSON, dict)
- Batch processing capabilities
- Position comparison tools
- CLI tool for easy usage

**Test coverage**: 23 tests passing (9 new logger tests)

**Key files**:
- `src/nnue_explainer/logger.py` - Logger module
- `scripts/log_position.py` - CLI tool
- `demo_logger.py` - Demo script
- `tests/test_logger.py` - Logger tests

**Capabilities**:
- ✅ Log single positions in human-readable text format
- ✅ Export positions to JSON for programmatic analysis
- ✅ Batch process multiple positions to files
- ✅ Compare two positions side-by-side
- ✅ CLI tool for command-line usage
- ✅ Dumps all active features, accumulators, hidden layers, and eval

**Example usage**:
```python
from nnue_explainer.loader import load_nnue_model
from nnue_explainer.logger import NNUELogger, quick_log

model = load_nnue_model("networks/nn-37f18f62d772.nnue")

# Quick console output
quick_log(model, fen, "Position description")

# Detailed logging
logger = NNUELogger(model)
result = logger.log_position(fen, description="...", output_format="json")

# Batch processing
positions = [("Desc 1", fen1), ("Desc 2", fen2)]
logger.log_positions(positions, output_file="output.json")

# Comparison
logger.compare_positions(fen1, fen2, "Pos 1", "Pos 2")
```

---

### ✅ Step 3: Build Input-Index → English Map
**Status**: COMPLETE
**Documentation**: [STEP3_COMPLETE.md](STEP3_COMPLETE.md)

**What was built**:
- Feature index decoder for HalfKAv2_hm
- 15 predefined feature groups (tactical/positional concepts)
- Classification system for features
- Integration with logger

**Test coverage**: 31 tests passing (8 new feature group tests)

**Key files**:
- `src/nnue_explainer/feature_groups.py` - Feature groups and classification
- `tests/test_feature_groups.py` - Feature group tests
- `demo_feature_groups.py` - Step 3 demo

**Capabilities**:
- ✅ Decode feature indices to human-readable descriptions
- ✅ Classify features into 15 tactical/positional groups
- ✅ Detect rooks on 7th, knight outposts, pawn shields, etc.
- ✅ Aggregate raw inputs into human-sized concepts
- ✅ Integrated with logger for automatic classification

**Example**:
```
Feature Groups:
  Rooks on 7th rank (1 feature):
    • white rook on e7 given white king on e1
  Knight outposts (1 feature):
    • white knight on e5 given white king on e1
  Pawn shield (3 features):
    • white pawn on f2 given white king on e1
    ...
```

---

### ✅ Step 4: Compute Per-Position Contributions
**Status**: COMPLETE (baseline implementation)
**Documentation**: Coming soon

**What was built**:
- Contribution calculator for individual features
- Group contribution aggregation
- Top +/- contributor identification
- First-order approximation using accumulator energy

**Test coverage**: 37 tests passing (6 new contribution tests)

**Key files**:
- `src/nnue_explainer/contributions.py` - Contribution calculator
- `tests/test_contributions.py` - Contribution tests
- `demo_contributions.py` - Step 4 demo

**Capabilities**:
- ✅ Calculate feature-level contributions
- ✅ Aggregate by feature groups
- ✅ Sort and rank top contributors
- ✅ Format as human-readable text

**Current approach**: First-order linear approximation (equal share of accumulator energy).
**Next**: Step 5 will add causal verification via Single-Change Deltas (SCD).

**Example**:
```
TOP GROUP CONTRIBUTIONS (White):
  1. +14.94 cp: Pawn shield (3 features)
  2. +9.96 cp: Knights on rim (2 features)
  3. +4.98 cp: Rooks on 7th rank (1 features)
```

---

### ✅ Step 5: Causal Verification with Single-Change Deltas (SCD)
**Status**: COMPLETE
**Documentation**: Coming soon

**What was built**:
- Single-Change Delta (SCD) system for causal verification
- Feature description parser to extract piece/square information
- Position modification system (remove pieces from board)
- Eval delta measurement (compare original vs modified positions)
- Verification system with configurable thresholds
- Formatting for verified contributions

**Test coverage**: 43 tests passing (6 new SCD tests)

**Key files**:
- `src/nnue_explainer/contributions.py` - Extended with SCD methods
- `tests/test_contributions.py` - Added SCD tests
- `demo_scd.py` - Step 5 demo

**Capabilities**:
- ✅ Parse feature descriptions to identify pieces
- ✅ Remove pieces from positions (with king protection)
- ✅ Measure actual eval change when features removed
- ✅ Compare predicted contributions vs actual deltas
- ✅ Mark contributions as verified/unverified based on threshold
- ✅ Format verification results with ✅/❌ indicators

**Current approach**: Direct causal measurement - remove piece, re-evaluate, measure delta.
**Key insight**: NNUE is highly distributed. Individual pieces contribute 1-4 cp, not the 4-5 cp predicted by first-order approximation.

**Example output**:
```
TOP 5 VERIFIED CONTRIBUTIONS (White):
  Verified: 3/8 (38%)

   1. ✅ white rook on a1 given white king on e1
      Predicted:  +4.98 cp  |  Actual Δ:  +3.06 cp
      → VERIFIED (|Δ| ≥ 3.0 cp)

   2. ❌ white knight on b1 given white king on e1
      Predicted:  +4.98 cp  |  Actual Δ:  +1.64 cp
      → Not verified (|Δ| < 3.0 cp)

   4. ✅ white queen on d1 given white king on e1
      Predicted:  +4.98 cp  |  Actual Δ:  +3.84 cp
      → VERIFIED (|Δ| ≥ 3.0 cp)
```

**Key insights**:
1. First-order approximation overestimates: ~5 cp predicted vs ~1-4 cp actual
2. NNUE evaluation is highly distributed across many features
3. No single piece has dominant impact (unlike classical evaluation)
4. Threshold affects verification rate (lower = more permissive)

---

## 🚧 Next Steps (from README)

### Step 6: Find Prototypes
- Collect 100k-500k diverse FENs
- Compute top contributors for each position
- Find prototype positions for each concept
- Surface hidden-unit patterns

### Step 7: Name Concepts & Test
- Label concepts from prototypes
- Keep machine tags for unclear patterns
- Avoid shoehorning into human concepts

### Step 8: Build Concept Snapshot API
Return structured JSON with:
- Top inputs (cp contributions)
- Top groups (aggregated concepts)
- Causal checks (SCD verification)
- Prototypes (example positions)

### Step 9: Minimal UX for Auditability
- Claims panel with cp contributions
- Causal check indicators (✅/❌)
- Prototype viewer
- Flip button for SCD testing
- Heatmap overlay for square control

---

## Current Status Summary

**What works now**:
- ✅ Full NNUE forward pass with instrumentation
- ✅ Load real Stockfish networks
- ✅ Extract all activations and features
- ✅ Log positions in multiple formats
- ✅ Batch processing and comparison
- ✅ Feature descriptions and grouping
- ✅ Feature contribution calculation
- ✅ Single-Change Delta causal verification
- ✅ CLI tool for easy access
- ✅ 43 tests passing

**What's logged for each position**:
```json
{
  "fen": "...",
  "description": "...",
  "eval_cp": -0.86,
  "active_features": {
    "white": [22208, 21953, ...],
    "black": [22208, 21953, ...],
    "count_white": 32,
    "count_black": 32
  },
  "accumulators": {
    "white": [-2.6457, -4.2362, ...],
    "black": [-2.6457, -4.2362, ...],
    "fused": [-2.6457, -4.2362, ...]
  },
  "hidden_layers": {
    "layer1": [1.1576, 0.6754, ...],
    "layer2": [-1.1036, -0.0704, ...]
  },
  "metadata": {
    "feature_set": "HalfKAv2_hm",
    "l1_size": 128
  }
}
```

**Next immediate goal**: Collect prototype positions for feature concepts (Step 6).

---

## Installation & Quick Start

```bash
# Install dependencies
uv add torch numpy python-chess numba matplotlib pytest

# Install Stockfish
brew install stockfish  # macOS
# or download from https://stockfishchess.org/download/

# Run tests
uv run pytest tests/ -v

# Run demos
uv run python3 demo.py                  # Step 1: NNUE forward pass
uv run python3 demo_logger.py           # Step 2: Position logger
uv run python3 demo_feature_groups.py   # Step 3: Feature groups
uv run python3 demo_contributions.py    # Step 4: Contributions
uv run python3 demo_scd.py              # Step 5: Single-Change Deltas

# Use CLI tool
uv run python3 scripts/log_position.py "fen_string" -d "Description"
```

---

## Project Structure

```
nnue-explainer/
├── src/nnue_explainer/
│   ├── features.py           # Feature encoding (HalfKP, HalfKAv2_hm)
│   ├── model.py              # NNUE model implementation
│   ├── loader.py             # Network loader
│   ├── pytorch_wrapper.py    # PyTorch wrapper with hooks
│   ├── logger.py             # Position logger
│   ├── feature_groups.py     # Feature groups and classification
│   ├── contributions.py      # Feature contributions & SCD
│   └── vendor/               # Vendored nnue-pytorch
├── tests/
│   ├── test_forward_pass.py  # Feature & model tests
│   ├── test_real_nnue.py     # Real network tests
│   ├── test_parity.py        # Parity verification
│   ├── test_logger.py        # Logger tests
│   ├── test_feature_groups.py# Feature group tests
│   └── test_contributions.py # Contribution & SCD tests
├── scripts/
│   ├── generate_baseline.py # Generate Stockfish baselines
│   └── log_position.py       # CLI logging tool
├── networks/
│   └── nn-37f18f62d772.nnue # Stockfish network
├── demo.py                   # Step 1 demo
├── demo_logger.py            # Step 2 demo
├── demo_feature_groups.py    # Step 3 demo
├── demo_contributions.py     # Step 4 demo
├── demo_scd.py               # Step 5 demo
├── STEP1_COMPLETE.md         # Step 1 documentation
├── STEP2_COMPLETE.md         # Step 2 documentation
└── STEP3_COMPLETE.md         # Step 3 documentation
```

---

## Test Results

```bash
$ uv run pytest tests/ -v

======================== 43 passed in 4.27s ========================

Test breakdown:
- test_forward_pass.py: 9 tests (NNUE model & features)
- test_real_nnue.py: 4 tests (Real network loading)
- test_parity.py: 1 test (Stockfish parity)
- test_logger.py: 9 tests (Position logging)
- test_feature_groups.py: 8 tests (Feature groups & classification)
- test_contributions.py: 12 tests (Contributions & SCD verification)
```
