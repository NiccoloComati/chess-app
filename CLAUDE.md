# Chess practical-move optimizer

Working context for this repo. Phase 1 (scope and feasibility) is done; see "Phase 1 findings". Do not start a new phase until asked. The approach below is a starting hypothesis, so challenge it where you see a better option.

## Goal

Build a small tool, similar in spirit to a poker optimizer, that answers: "which move scores best in practice against a human of a given rating?" This differs from "which move is objectively strongest?", which Stockfish already answers.

Chess has no hidden information, so there is no bluffing or range balancing to solve. The useful poker analogy is exploitative play: choosing moves based on how a particular kind of opponent is likely to respond.

**Confirmed (2026-12-22):** the target is recommending the best practical move, not predicting match results.

**Intended use:** preparation and post-game analysis only. Using it during live games breaks fair-play rules, so do not design for live assistance.

## Proposed approach

Combine an engine, a model of human moves, and a model of human results:

1. Stockfish proposes a short list of sound candidate moves (roughly 5 to 10).
2. For each candidate, a human-move model (Maia-3) estimates the probability of each opponent reply at the opponent's rating.
3. An outcome model trained on human games estimates the win probability of each resulting position, given ratings and clocks.
4. Candidates are ranked by expected score:

   `value(move) = sum over replies of P(reply | position, rating) * expected_score(position after reply, ratings, clocks)`

5. Optionally, an LLM explains the ranking in plain English. It does not choose or calculate moves.

The outcome model should reflect results between humans, not engine evaluation. A position that is equal for Stockfish may be much harder for one side to play.

Known weakness: looking one reply ahead misses deeper traps. Extending the search comes later, once the simple version works.

## What the research says

These figures come from different papers and test sets, so do not compare them directly across bullets. Some were read from abstracts or summaries: check the paper before relying on a number.

- **Simple statistics:** a cheap, necessary baseline for outcomes. In the ChessMimic blitz study, ratings alone gave an AUC of 0.555, a logistic model with material, ratings, and clocks gave 0.701, and a transformer gave 0.777. Log loss was 0.6905, 0.6265, and 0.5647 respectively.
- **Stockfish:** the right tool for objective strength, but weaker at predicting human moves. The Maia-2 paper reports Maia models beating Stockfish and Leela by roughly 5 to 15 percentage points.
- **Human-move models:** Maia-3 (79M parameters) reports 57.1% move-matching accuracy. On a similar test reconstructed by the ChessMimic authors, the 5M, 23M, and 79M versions scored 55.7%, 56.8%, and 57.3%, so the small model gives up little. The ceiling is well below 100% because people vary their choices in the same position.
- **General LLMs:** a poor fit for calculation. Results depend heavily on setup: one 2026 benchmark put its best model at 1149 Elo, while a newer informal test had one model near 1915.
- **Transformers trained on chess:** the architecture is not the problem. DeepMind's 270M model, trained on Stockfish evaluations, reached 2895 Lichess blitz Elo without search.
- **Human model plus engine:** MATILDA re-ranks Maia-3 predictions using engine scores. Below 2500 it tracks Maia-3 (engine features were not computed there); its log-loss gains are 1.7% at 2500–2800 and 4.3% at 2800+. It predicts moves only, and does not test exploiting mistakes.
- **Verified in phase 1** (from the papers' full text, partly via extracted summaries): the ChessMimic outcome figures above (its Table 9) and the Maia-3 accuracies. The Maia-3 paper itself reports 55.4% / 56.6% / 57.1% for 5M / 23M / 79M, and no calibration measure.

**Possible gap:** a quick search found no paper on choosing moves to exploit likely human errors. This is not a proper literature review, so do not describe the idea as novel without one.

## Resources

- Maia-3: https://github.com/CSSLab/maia3 (inference code; paper: https://arxiv.org/abs/2605.19091)
- Maia-2: https://github.com/CSSLab/maia2 (paper: https://arxiv.org/abs/2409.20553)
- Allie, human-like play with adaptive search: https://github.com/ippolito-cmu/allie (paper: https://arxiv.org/abs/2410.03893)
- ChessMimic, move, clock, and outcome prediction: https://arxiv.org/abs/2606.04473
- MATILDA, human policy plus engine search: https://arxiv.org/abs/2606.25176
- DeepMind searchless chess and the ChessBench dataset: https://github.com/google-deepmind/searchless_chess (paper: https://arxiv.org/abs/2402.04494)
- Lichess public game data, the main data source used by the human-move papers

## Plan

Each phase should produce something testable before the next begins.

1. **Scope and feasibility.** Settle the open questions below. Confirm that the Maia-3 weights and Stockfish run on the available hardware, and check the licenses.
2. **Data and outcome baseline.** Take a manageable sample of Lichess games. Fit ratings-only and logistic outcome models, evaluated on later games than those used for training.
3. **Move ranker.** Connect Stockfish candidates, Maia-3 replies (starting with the 5M model), and the baseline outcome model. Compare its choices with Stockfish's on real positions.
4. **Evaluation.** Test whether the recommendations beat Stockfish's top choice in practical terms, and for which ratings and time controls.
5. **Extensions, only if justified.** A stronger outcome model, deeper search, personalization to a specific opponent, LLM explanations, and an interface.

## Principles

- Start simple. Add complexity only when it improves results on held-out games.
- Judge probabilities by log loss and calibration, not accuracy alone.
- Split data by time and by game, so positions from one game never appear in both training and test sets.
- Reuse pretrained models before training new ones.

## Decisions (2026-12-22)

- **Target:** best practical move.
- **First scope:** Lichess rated blitz, ratings 1200–2000.
- **Strength trade-off:** a tunable margin, starting at 50 centipawns below Stockfish's best; the value is set by evaluation results.
- **Form:** Python package (`practical/`) plus scripts and notebooks. An interface comes later, if at all.
- **Use:** personal, not distributed. AGPL (Maia-3), GPL (Stockfish) and PolyForm Noncommercial (ChessMimic) are fine on that basis; revisit before sharing anything.
- **Validation plan:** (1) check each component's calibration on held-out human games: if both the reply model and the outcome model are calibrated, the one-reply value is sound by construction; (2) simulate games against a different human model (Maia-2 or Allie) from the one driving recommendations, to limit circularity; (3) real-game results only as supporting evidence, adjusted for evaluation and ratings.
- **Test data must postdate Maia-3's training window (Jan 2023 – Jul 2025).** Use games from Aug 2025 on for any evaluation involving Maia-3.

## Open questions

- Data storage for phase 2 (deferred until the data size is known): stream and filter, or download whole months (~30 GB each)?
- Should decided positions (|eval| >= 300cp, half of all blitz positions in the phase 1 sample) be in scope? Practical choices there are about converting or saving games, which may matter more than choices in balanced positions.
- How fast must an answer be? Currently about 1–3 s per position, dominated by Stockfish.

## Local setup

Large files stay out of the repo, which sits in OneDrive. Root: `C:\Users\nicco\chess-local` (override with `CHESS_LOCAL`; see `practical/paths.py`).

- `bin/stockfish.exe`: Stockfish 19 (official Windows x86-64 universal build).
- `third_party/maia3`, `third_party/maia2`: clones; Maia-3 installed editable into the venv. Weights cached by Hugging Face (`~/.cache/huggingface`).
- `data/phase1/`: the 3,000-game sample and probe logs.
- Python venv: `C:\Users\nicco\venvs\chess-app` (Python 3.11, PyTorch 2.14.1 + CUDA 13.0). See `requirements.txt`.
- Hardware: Core Ultra 9 185H, 64 GB RAM, RTX 4060 Laptop (8 GB). Stockfish runs fastest at 8 threads here (16 is slower on this hybrid CPU).

## Code so far

- `practical/maia.py`: batch wrapper giving Maia-3's full legal-move distribution and value-head WDL. Matches the reference engine to 1e-7 (`tests/test_maia_wrapper.py`). Pass boards with their move stack: history changes the predicted distribution by 5–20% (total variation distance).
- `practical/engine.py`: Stockfish candidates via python-chess.
- `scripts/sample_lichess.py`: streams a monthly Lichess dump and keeps filtered blitz games without storing the dump.
- `scripts/smoke_models.py`, `scripts/probe_phase1.py`: phase 1 checks.
- `practical/ranker.py`: the one-reply ranker, layer by layer (candidates, replies, outcomes, ranking). Outcome model is Maia-3's value head; Stockfish's view of each reply is computed alongside for comparison.
- `scripts/eval_pick_vs_sf.py`: paired test of the pick against Stockfish #1. Samples one real position per game, ranks it, and where the two moves differ plays each out `--rollouts` times with Maia-2 (blitz) on both sides at the real ratings; unfinished games after 160 plies are adjudicated by Stockfish (+-300cp). Stages `rank`, `simulate`, `report` are resumable; output in `data/eval/<run>/`. Maia-2 is a different model from Maia-3, but both learn from Lichess, so the test is not fully independent. Play-outs have no clocks.
- `practical/maia2_sim.py`: batched Maia-2 sampler, matched to the reference to < 1e-3 (`tests/test_maia2_sim.py`). Note: encode the en passant square only when an en passant capture is legal, as in FEN; python-chess keeps it after every double push, and passing it shifted Maia-2's probabilities by up to 0.12.
- `demo/`: local web demo of each layer (`python demo/server.py`, then http://127.0.0.1:8765). Standard library server, no front-end dependencies. Link parameters: `fen`, `moves`, `white`, `black`, `flip`, `analyze=1`, `theme`, `hover`. `/eval` shows evaluation runs (`?run=<name>`). Piece images are the cburnett set (GPLv2+, see `demo/static/pieces/LICENSE.md`). Stockfish on 8 threads is not deterministic, so near-equal candidates can change between runs.

## Phase 1 findings (2026-12-22)

Sample: 3,000 rated blitz games from the start of November 2026 (Normal or Time forfeit terminations, clocks present), positions from move 11 on.

- **Runs locally.** Maia-3 5M / 23M / 79M use 0.15 / 0.35 / 0.8 GB of GPU memory and process about 940 (5M) and 550 (79M) positions per second in batches (23M not timed after the wrapper fix). Stockfish with 10 candidates takes 0.8 s at depth 12 and 1.7 s at depth 14 (8 threads), more in complex positions: cap time per position.
- **Maia-3 move probabilities are well calibrated** on these post-training games (60,000 positions, 5M model): top-1 56.4%, log loss 1.32, expected calibration error 0.0014. Accuracy rises with rating (52.9% under 1200, 57.9% at 2000+). Positions with under 30 s on the clock are predicted no worse (57.6%), although Maia-3 trained without them.
- **Maia-3's value head is a usable first outcome model, but overconfident when the game looks decided.** Soft-label log loss 0.596, against 0.690 for the Elo formula alone. When it predicts 0.95 the side to move scores 0.89; at 0.85, 0.80. It has no clock input, which is the likely cause. Not comparable with ChessMimic's figures (different sampling of positions).
- **Headroom** (200 positions, one per game, clock >= 30 s, Stockfish depth 14 capped at 2 s): 52% are already decided (|eval| >= 300cp). Of the balanced ones, 59% have two or more moves within 50cp. A rough one-reply ranking (Maia-3 replies, Maia-3 value head) picks a different move from Stockfish in 34 of those 56 positions (17% of all), giving up a median 24cp. Many of these gaps are within Stockfish's depth-to-depth noise and the value head's precision, so disagreement is frequent but its benefit is unproven.

## Suggested phase 2 changes

- Use Maia-3's value head as the starting outcome model alongside the logistic baselines. Add Stockfish evaluation and clocks as features, and recalibrate (for example, a logistic layer over value-head logit, eval, ratings and clocks).
- Evaluate on games from Aug 2025 on, split by game and by time.
- Use a larger sample spread over a month, not just its first hours.
