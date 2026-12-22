"""One-reply practical move ranker (the CLAUDE.md formula), layer by layer.

  value(move) = sum over replies r of P(r | position after move, opponent rating)
                                     * E[score | position after move and r]

Layers:
  1. Stockfish proposes candidates (multipv) with centipawn scores.
  2. Maia-3 gives the opponent's reply distribution after each candidate.
  3. An outcome model scores each position after a reply. Here: Maia-3's value
     head (human-game outcomes, both ratings, no clocks). Optionally Stockfish
     evaluates the same positions, converted to an "engine-implied" score with
     the Lichess win% formula, for comparison.
  4. Candidates are ranked by expected score; those more than `margin` cp below
     Stockfish's best are shown but not eligible.

Perspective: "you" are the side to move at the root.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import chess
import chess.engine

from .engine import candidates as sf_candidates
from .maia import Maia3


def engine_score(cp: float) -> float:
    """Lichess win% formula (rating-agnostic), as an expected score in [0, 1]."""
    return 1 / (1 + math.exp(-0.00368208 * cp))


@dataclass
class Settings:
    self_elo: int = 1500
    oppo_elo: int = 1500
    multipv: int = 8
    depth: int = 16
    time_cap: float = 3.0
    margin: int = 50
    mass: float = 0.95        # keep replies until this much probability is covered
    max_replies: int = 12
    leaf_engine: bool = True  # also evaluate leaves with Stockfish
    leaf_depth: int = 10


@dataclass
class Reply:
    move: chess.Move
    san: str
    prob: float               # renormalised over kept replies
    raw_prob: float
    wdl: tuple[float, float, float]  # for you, after the reply
    score: float              # Maia value head expected score for you
    engine_cp: int | None = None
    engine_score: float | None = None
    terminal: str | None = None


@dataclass
class Candidate:
    move: chess.Move
    san: str
    cp: int
    sf_rank: int
    eligible: bool
    fen_after: str
    terminal: str | None = None
    replies: list[Reply] = field(default_factory=list)
    coverage: float = 0.0
    value: float = 0.0
    engine_value: float | None = None


def _terminal_score(board: chess.Board, you: chess.Color) -> tuple[float, str] | None:
    if not board.is_game_over(claim_draw=False):
        return None
    if board.is_checkmate():
        return (1.0 if board.turn != you else 0.0), "checkmate"
    return 0.5, "draw"


def rank(board: chess.Board, maia: Maia3, eng: chess.engine.SimpleEngine,
         s: Settings) -> dict:
    you = board.turn
    timings = {}

    t = time.perf_counter()
    raw = sf_candidates(eng, board, multipv=s.multipv, depth=s.depth, time_limit=s.time_cap)
    timings["stockfish_candidates"] = time.perf_counter() - t
    if not raw:
        return {"candidates": [], "timings": timings}
    best_cp = raw[0][1]

    cands: list[Candidate] = []
    for i, (m, cp) in enumerate(raw):
        b1 = board.copy()
        b1.push(m)
        c = Candidate(m, board.san(m), cp, i + 1, best_cp - cp <= s.margin, b1.fen())
        term = _terminal_score(b1, you)
        if term:
            c.value, c.terminal = term
            c.engine_value = term[0]
            c.coverage = 1.0
        cands.append(c)

    # Layer 2: opponent replies (side to move after the candidate is the opponent).
    t = time.perf_counter()
    live = [c for c in cands if c.terminal is None]
    after = []
    for c in live:
        b1 = board.copy()
        b1.push(c.move)
        after.append(b1)
    reply_outs = maia.predict(after, s.oppo_elo, s.self_elo) if after else []
    leaves, owners = [], []
    for c, b1, ro in zip(live, after, reply_outs):
        cum = 0.0
        for r, p in zip(ro.moves, ro.probs):
            b2 = b1.copy()
            b2.push(r)
            c.replies.append(Reply(r, b1.san(r), p, p, (0, 0, 0), 0.0))
            leaves.append(b2)
            owners.append(c)
            cum += p
            if cum >= s.mass or len(c.replies) >= s.max_replies:
                break
        c.coverage = cum
    timings["maia_replies"] = time.perf_counter() - t

    # Layer 3: outcome after each reply (you are to move again).
    t = time.perf_counter()
    leaf_outs = maia.predict(leaves, s.self_elo, s.oppo_elo) if leaves else []
    flat = [r for c in live for r in c.replies]
    for r, b2, lo in zip(flat, leaves, leaf_outs):
        term = _terminal_score(b2, you)
        if term:
            r.score, r.terminal = term
            r.wdl = (term[0], 0.0, 1 - term[0]) if term[1] == "checkmate" else (0.0, 1.0, 0.0)
        else:
            r.wdl = lo.wdl
            r.score = lo.wdl[0] + 0.5 * lo.wdl[1]
    timings["maia_outcomes"] = time.perf_counter() - t

    if s.leaf_engine and flat:
        t = time.perf_counter()
        for r, b2 in zip(flat, leaves):
            if r.terminal:
                r.engine_score = r.score
                r.engine_cp = 10000 if r.score == 1 else (-10000 if r.score == 0 else 0)
                continue
            info = eng.analyse(b2, chess.engine.Limit(depth=s.leaf_depth, time=0.5))
            cp = info["score"].pov(you).score(mate_score=10000)
            r.engine_cp = cp
            r.engine_score = engine_score(cp)
        timings["stockfish_leaves"] = time.perf_counter() - t

    # Layer 4: combine.
    for c in live:
        tot = sum(r.raw_prob for r in c.replies)
        for r in c.replies:
            r.prob = r.raw_prob / tot
        c.value = sum(r.prob * r.score for r in c.replies)
        if s.leaf_engine:
            c.engine_value = sum(r.prob * r.engine_score for r in c.replies)

    eligible = [c for c in cands if c.eligible]
    pick = max(eligible, key=lambda c: c.value)
    return {"candidates": cands, "pick": pick, "sf_pick": cands[0], "timings": timings}
