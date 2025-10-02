# NNUE-EXPLAINER

ok, deep breath. nnue-explainer = model-native concept pilot. the goal is to extract what the net already “knows” (no retraining) and turn that into usable, falsifiable explanations. since we locked in nnue (stockfish-style) we get a much easier path than lc0: the inputs are explicit piece-square features relative to each king, updates are incremental, and the network is shallow. tl;dr: you can read what matters almost straight off the wires.

quick refresher (why nnue is friendly for this): nnue encodes features like “white knight on c3 when white king on g1” (and analogs for black), sums them into per-king accumulators, fuses them, passes through two small relu layers, outputs a centipawn eval. only a few input bits change per move, so the eval can be updated fast with an incremental trick ￼ ￼.

⸻

what you’re building (artifact checklist)
	•	a logger that, for any fen, dumps:
	•	active nnue input features (which piece-square-relative-to-king bits are on)
	•	the two accumulator vectors (one per king)
	•	the hidden-layer vectors and final eval
	•	a contribution calculator: “top-N inputs that pushed eval up/down, in centipawns”
	•	a causal probe: single-change deltas (scd) that flip one input (e.g., move a piece off a square) and re-eval incrementally
	•	a prototype finder: positions where a recurring pattern (group of inputs or a hidden unit) fires hard
	•	an explanation sketcher: turn contributions + protos into short, testable claims (and later feed that into your phase-0 explainer)

⸻

step 0 — install + sanity
	1.	get a recent stockfish binary + its .nnue file.
	2.	verify engine evals for a random fen set so you have a baseline to compare against later. (you’re going to mirror some math; make sure you can check parity ±1–2 cp.)

⸻

step 1 — instrument the forward pass (no training, no drama)

two easy routes:
	•	engine hook (c++): add prints around the nnue evaluator to dump:
	•	(a) the on-bits for inputs (piece, square, king square)
	•	(b) the per-king 256-dim accumulator values
	•	(c) the final 512-vec after fusion, then hidden-layer outputs, then eval
(you’re piggy-backing the exact math the engine uses, so it’s faithful.)
	•	python mirror (nice for notebooks): use a loader that reads the .nnue weights into numpy/torch, re-implement the forward (it’s tiny: affine → clip → affine → relu → affine), and confirm eval parity on a sample. once mirrored, you can attach forward hooks trivially.

why this works: the nnue pipeline is fixed-shape and shallow, so instrumentation is simple and the semantics of each input are explicit (piece × square × king-square) ￼.

gate: for 100 random fens, your mirrored/printed evals match stockfish to within ~1–2 cp. if not, fix before proceeding.

⸻

step 2 — build the input-index → english map

each input bit corresponds to something like:
	•	“white knight on c3 given white king on g1”
	•	“black rook on e7 given black king on g8”

build a lookup that renders that in english. also define compact feature groups you care about (e.g., rooks_on_7th, outposts_on_e5/d5, pawn_shield_g2/g3). you’ll use these to aggregate raw inputs into human sized claims.

⸻

step 3 — compute per-position contributions (what mattered here)

for a given fen:
	1.	run forward; capture:
	•	active inputs (bits) + their first-layer weights and bias
	•	accumulator(s) after applying those weights
	•	hidden layers + final eval
	2.	compute local attributions:

	•	input contribution (first order): for each active input bit i, contribution is roughly w_i (after quantization/clipping) times its effect through the shallow stack. because the net is small, a linear approximation is serviceable; you can refine by single-change deltas (below).
	•	grouped contributions: sum contributions over your feature groups (e.g., “rook on 7th” = sum of all inputs that encode a rook on rank 7 under current king squares).

	3.	sort top + and top − contributors; emit a compact list like:

	•	+0.18: ROOK_ON_7TH (white rook e7 vs Kg8)
	•	+0.11: OUTPOST_Ne5 (white knight e5 vs Kg8)
	•	−0.15: PAWN_SHIELD_Bg7 (black fianchetto vs Kg8)

this is already a usable, nnue-native “why the eval likes this” snapshot.

⸻

step 4 — causal verification with single-change deltas (scd)

never trust attribution without a poke.

for each top contributor:
	•	remove/move the enabling piece to a neutral square without breaking legality (or just flip the input in the mirror), recompute eval incrementally (same accumulators trick nnue uses) and log Δeval.
	•	for grouped concepts, flip the minimal subset (e.g., nudge the rook off 7th) to isolate effect.
	•	keep only contributors whose removal predictably reduces (if positive) or increases (if negative) eval by ≥ a small threshold (say 5–10 cp).

this step is cheap in nnue land bc only a handful of input bits change per edit ￼.

gate: on a balanced sample of fens, ≥70–80% of your top-5 contributors pass the causal check. if not, your grouping or linear approximation is borked; iterate.

⸻

step 5 — find prototypes (recurring patterns, not one-offs)

now scale a bit:
	•	collect, say, 100k–500k diverse fens (your games + lichess dumps).
	•	for each fen, compute:
	•	top contributors (per input + per group)
	•	hidden layer vector(s)
	•	prototype by group: for each group, keep the top-k fens where that group’s (causally verified) contribution is max. these are your “prototypical positions” for that concept.
	•	hidden-unit surfacing (optional): sometimes a 2-layer relu unit encodes a composite tactic (“rook battery on e-file + king on g8 shaky”). take each hidden unit h, grab top-k fens where h is largest, and treat that cluster as a candidate machine-native concept. then back-project which input groups co-occur.

now you have a gallery of concrete boards for each concept: not vibes, but positions where flipping the enablers moves eval.

⸻

step 6 — name gently, test mercilessly
	•	name last. look at 10–20 prototypes; propose a short label (“rook-on-7th squeeze”, “e5 outpost vs …”). if it doesn’t generalize across prototypes, keep a machine tag (e.g., g072_outpost_mix) and move on.
	•	avoid shoehorning. nnue’s ontology is king-relative; the same “human concept” can split into multiple king-square cases. let that happen; unify later if it actually helps.

⸻

step 7 — wire a concept snapshot api (for phase 0 to consume)

return something like:

{
  "fen": "<...>",
  "eval_cp": 37,
  "top_inputs": [
    {"cp": +18, "desc": "white rook on e7 vs Kg8"},
    {"cp": +11, "desc": "white knight on e5 vs Kg8"}
  ],
  "top_groups": [
    {"cp": +29, "key": "ROOKS_ON_7TH"},
    {"cp": +11, "key": "OUTPOST_E5"}
  ],
  "causal_checks": [
    {"key": "ROOKS_ON_7TH", "delta_cp": -23, "passed": true}
  ],
  "prototypes": {"ROOKS_ON_7TH": ["<fen1>", "<fen2>", "<fen3>"]}
}

your phase-0 explainer can now say: “eval favors ROOKS_ON_7TH (+0.23) and OUTPOST_E5 (+0.11). if you lose the 7th-rank rook, eval drops ~0.23. plan: keep the rook on the 7th; trade their g7-bishop only if it doesn’t free their king.”

⸻

step 8 — minimal ux for auditability
	•	right panel = claims with cp contributions and a ✅/❌ causal check
	•	click a claim → show prototypes (3 boards) + a “flip” button that runs the scd and overlays Δeval
	•	tiny heatmap overlay for “squares whose control most boosts eval” based on scd on off-board stubs (doorways)

⸻

guardrails, gotchas, reality checks
	•	linearity is approximate. it’s a shallow relu net; interactions exist. scd fixes most illusions.
	•	king-relative quirks. same motif can appear as different input groups depending on king squares; don’t prematurely merge them.
	•	don’t overfit to quiet-only. “quiet positions” are great for stable eval signals (and are legit in nnue training ￼), but for tactics you’ll also want positions near tactical thresholds—just remember your scd + (later) a tiny forcing search to keep you honest.
	•	parity checks save your life. re-eval a random fen set every time you change logging/math; drift means a bug.

⸻

how this dovetails into your phase 0
	•	you now have machine-native features with cp values and prototypes. phase 0 can consume that to write short, checkable rationales (“this plan keeps your rook on the 7th; losing it costs ~0.23”).
	•	you can already do tactic doorways (forks, pins, skewer set-ups) by running scd over enabling inputs and ranking the squares/pieces whose presence toggles the tactic score (we sketched this earlier).
	•	when you later add language, you’ll have a ground truth scaffold (numbers + prototypes) to keep the prose from hallucinating.

⸻

tl;dr build order (copy/paste to your tracker)
	1.	hook: dump inputs, accumulators, hiddens, eval (match engine ±1–2 cp).
	2.	map: input-index → english + feature groups.
	3.	contribs: compute top inputs/groups; show cp values.
	4.	scd: single-change deltas; keep only contributors that survive causally.
	5.	protos: top-k positions per group/hidden unit.
	6.	api: concept snapshot json for phase 0.
	7.	ux: claim list + prototypes + “flip” button.
	8.	iterate: raise causal threshold; prune unstable groups; add tactic-doorway views.

do this and you’ve gone from zero → one: a working nnue-native concept miner that produces numbers, not vibes, and feeds directly into teachable explanations.

⸻

receipts (skim once, refer when stuck)
	•	nnue’s incremental update trick + shallow architecture (why this is feasible), and the king-relative input → accumulator → shallow relu stack ￼ ￼.
	•	dataset note (why “quiet” positions stabilize feature signals when you do wider mining) ￼.

want me to spec the exact input bit schema (half-kp style) you should decode and a minimal parity test script outline?
