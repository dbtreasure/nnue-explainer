# Step 3: Feature Descriptions & Groups - COMPLETE ✅

## Summary

Built a comprehensive system to map raw NNUE feature indices to human-readable descriptions and classify them into tactical/positional groups. This transforms thousands of low-level feature indices into interpretable chess concepts.

## What Was Built

### 1. Feature Description System (`src/nnue_explainer/features.py`)

**HalfKAv2_hm Index Decoder**
```python
def halfkav2_hm_index_to_description(feature_idx: int, is_white_pov: bool, king_sq: int) -> str
```

Decodes feature indices like `22208` into:
- "white rook on a1 given white king on e1"
- "black knight on f6 given black king on e8"

**Universal Feature Decoder**
```python
def feature_index_to_description(
    feature_idx: int,
    feature_set: str,
    is_white_pov: bool,
    king_sq: int,
) -> str
```

Works with both HalfKP and HalfKAv2_hm feature sets.

### 2. Feature Groups System (`src/nnue_explainer/feature_groups.py`)

**Defined 15 Feature Groups**:

**Rook Placement:**
- `ROOKS_ON_7TH` - Rooks on opponent's second rank
- `ROOKS_ON_OPEN_FILES` - Rooks on open files

**Knight Placement:**
- `KNIGHT_OUTPOSTS` - Knights on strong central squares (c5/c6, d5/d6, e5/e6, f5/f6)
- `KNIGHTS_ON_RIM` - Knights on edge squares (worse positioning)

**Bishop Placement:**
- `FIANCHETTO_BISHOPS` - Bishops on b2, g2, b7, g7
- `BISHOPS_ON_LONG_DIAGONAL` - Bishops on a1-h8 or h1-a8 diagonals

**Pawn Structure:**
- `PAWN_SHIELD` - Pawns shielding the king
- `PASSED_PAWNS` - Passed pawns
- `DOUBLED_PAWNS` - Doubled pawns
- `ISOLATED_PAWNS` - Isolated pawns
- `CENTRAL_PAWNS` - Pawns on d4, d5, e4, e5

**Piece Activity:**
- `PIECES_IN_CENTER` - Pieces controlling center
- `QUEEN_ACTIVITY` - Active queen placement
- `BACK_RANK_PIECES` - Major pieces on back rank

**King Safety:**
- `CASTLED_KING` - King on g1/g8 or c1/c8
- `EXPOSED_KING` - King in center without pawn shield

### 3. Classification System

**`classify_feature()`** - Classifies individual features into groups based on:
- Piece type and color
- Square location
- King position
- Board context

**`classify_position_features()`** - Classifies all features in a position:
```python
grouped = classify_position_features(
    fen,
    feature_indices,
    is_white_pov=True,
    feature_set="HalfKAv2_hm",
)
# Returns: Dict[str, List[Tuple[int, str]]]
# { "ROOKS_ON_7TH": [(feat_idx, "white rook on e7 given..."), ...], ... }
```

**`get_feature_groups_summary()`** - Human-readable summary of groups

### 4. Logger Integration

Updated `NNUELogger` to include:
- **`include_descriptions`** parameter - Add human-readable feature descriptions
- **`include_groups`** parameter - Add feature group classification

New log entry structure:
```python
{
    "fen": "...",
    "eval_cp": -0.86,
    "active_features": {
        "white": [22208, 21953, ...],
        "count_white": 32,
    },
    "feature_descriptions": {
        "white": [
            "white rook on a1 given white king on e1",
            "white knight on b1 given white king on e1",
            ...
        ],
    },
    "feature_groups": {
        "white": {
            "ROOKS_ON_7TH": [
                (feat_idx, "white rook on e7 given white king on e1")
            ],
            "KNIGHT_OUTPOSTS": [...],
            ...
        },
    },
    ...
}
```

## Example Outputs

### Starting Position
```
White Feature Groups:

  Back rank pieces (3 features):
    Major pieces on 1st/8th rank
      • white rook on a1 given white king on e1
      • white queen on d1 given white king on e1
      • white rook on h1 given white king on e1

  Knights on rim (2 features):
    Knights on edge squares (worse positioning)
      • white knight on b1 given white king on e1
      • white knight on g1 given white king on e1

  Pawn shield (3 features):
    Pawns shielding the king (f2/g2/h2 for white, f7/g7/h7 for black)
      • white pawn on d2 given white king on e1
      • white pawn on e2 given white king on e1
      • white pawn on f2 given white king on e1
```

### Position with Knight Outpost
```
FEN: rnbqkb1r/pppppppp/5n2/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1
Evaluation: -0.55 cp

White Feature Groups:

  Knight outposts (1 features):
    Knights on strong central squares (c5/c6, d5/d6, e5/e6, f5/f6)
      • white knight on e5 given white king on e1

  Pieces controlling center (1 features):
    Pieces on or attacking central squares (d4, d5, e4, e5)
      • white knight on e5 given white king on e1
```

### Position with Rook on 7th
```
FEN: r1bqkbnr/ppppRppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
Evaluation: +3.66 cp

White Feature Groups:

  Rooks on 7th rank (1 features):
    Rooks on the opponent's second rank (7th rank for white, 2nd for black)
      • white rook on e7 given white king on e1
```

## Test Coverage

**8 new tests added** (all passing):

### Feature Descriptions:
- ✅ Generate descriptions for starting position
- ✅ Encode/decode roundtrip verification
- ✅ All features decodable

### Feature Groups:
- ✅ Feature groups defined with metadata
- ✅ Classify starting position
- ✅ Detect knight outposts
- ✅ Detect rooks on 7th rank
- ✅ Generate human-readable summaries

**Total test suite**: 31 tests passing

## Usage Examples

### Basic Feature Description
```python
from nnue_explainer.features import feature_index_to_description

desc = feature_index_to_description(
    22208,  # Feature index
    "HalfKAv2_hm",
    is_white_pov=True,
    king_sq=chess.E1
)
# Returns: "white rook on a1 given white king on e1"
```

### Classify Position
```python
from nnue_explainer.feature_groups import classify_position_features

grouped = classify_position_features(
    fen,
    feature_indices,
    is_white_pov=True,
    feature_set="HalfKAv2_hm"
)

# Check for specific groups
if "ROOKS_ON_7TH" in grouped:
    print(f"Found {len(grouped['ROOKS_ON_7TH'])} rooks on 7th rank")
```

### Integrated Logging
```python
from nnue_explainer.loader import load_nnue_model
from nnue_explainer.logger import NNUELogger

model = load_nnue_model("networks/nn-37f18f62d772.nnue")
logger = NNUELogger(model)

# Log with descriptions and groups
result = logger.log_position(
    fen,
    description="Position",
    include_descriptions=True,
    include_groups=True,
)

# Access feature groups
for group_key, features in result['feature_groups']['white'].items():
    print(f"{group_key}: {len(features)} features")
```

## Key Achievements

1. **Human-Readable Descriptions**
   - Map raw indices to chess notation
   - Full piece, square, and king-relative information
   - Works with HalfKP and HalfKAv2_hm

2. **Tactical/Positional Groups**
   - 15 predefined chess concepts
   - Automatic classification of features
   - Aggregates thousands of inputs into human-sized claims

3. **Extensible Framework**
   - Easy to add new feature groups
   - Configurable classification rules
   - Metadata (name, description) for each group

4. **Seamless Integration**
   - Works with existing logger
   - Optional (can disable for performance)
   - JSON and text output formats

## Files Created/Modified

### Created:
- `src/nnue_explainer/feature_groups.py` - Feature groups and classification (300+ lines)
- `tests/test_feature_groups.py` - Test suite (160 lines)
- `demo_feature_groups.py` - Step 3 demo (100 lines)

### Modified:
- `src/nnue_explainer/features.py` - Added HalfKAv2_hm decoder, unified interface
- `src/nnue_explainer/logger.py` - Integrated descriptions and groups

## What This Enables

### Before Step 3:
```
Active features: [22208, 21953, 22082, 22339, ...]
```

### After Step 3:
```
Active features:
  • white rook on a1 given white king on e1
  • white knight on b1 given white king on e1
  • white bishop on c1 given white king on e1
  ...

Feature Groups:
  Rooks on 7th rank (1 feature)
  Knight outposts (2 features)
  Pawn shield (3 features)
```

## Next Steps

**Step 4**: Compute per-position contributions
- Calculate which features pushed eval up/down
- Assign centipawn values to features
- Sort top +/- contributors
- Link feature groups to eval changes

This will transform:
```
KNIGHT_OUTPOSTS: 2 features
```

Into:
```
KNIGHT_OUTPOSTS: +18cp (white knight on e5)
```

## Conclusion

✅ **Step 3 Complete**: Built a comprehensive system to map NNUE feature indices to human-readable descriptions and classify them into 15 tactical/positional groups. Aggregates raw inputs into interpretable chess concepts.

**31 tests passing** across the entire codebase.

Run the demo: `uv run python3 demo_feature_groups.py`
