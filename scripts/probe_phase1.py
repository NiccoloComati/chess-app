"""Phase 1 feasibility probes on a sample of recent Lichess blitz games.

1. Maia-3 move-probability calibration on games after its training window
   (top-1 accuracy, log loss, expected calibration error), by rating band and clock.
2. Maia-3 value head as an outcome model: log loss on the game result vs a
   ratings-only (Elo formula) baseline. The value head sees no clocks.
3. Headroom: how often Stockfish has 2+ moves within --margin cp of the best,
   and how often a rough one-reply ranking (Maia replies x Maia value head) picks
   a different move than Stockfish. This is a preview, not the phase 3 ranker.

Usage:
  python scripts/probe_phase1.py --pgn <sample.pgn> [--model maia3-5m]
"""
import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practical.engine import candidates, open_stockfish  # noqa: E402
from practical.maia import Maia3  # noqa: E402

RESULT_WHITE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def band(elo):
    if elo < 1200:
        return "<1200"
    if elo < 1600:
        return "1200-1599"
    if elo < 2000:
        return "1600-1999"
    return "2000+"


def load_positions(pgn_path, min_ply=20):
    """One record per position from ply min_ply on (Maia's test sets drop the first 10 moves)."""
    recs = []
    with open(pgn_path, encoding="utf-8") as f:
        gid = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            h = game.headers
            if h.get("Result") not in RESULT_WHITE:
                continue
            we, be = int(h["WhiteElo"]), int(h["BlackElo"])
            res_w = RESULT_WHITE[h["Result"]]
            base = int(h.get("TimeControl", "180+0").split("+")[0])
            clock = {chess.WHITE: float(base), chess.BLACK: float(base)}
            node = game
            ply = 0
            while node.variations:
                nxt = node.variations[0]
                board = node.board()
                mover = board.turn
                if ply >= min_ply:
                    recs.append({
                        "game": gid, "ply": ply, "board": board, "played": nxt.move,
                        "self_elo": we if mover == chess.WHITE else be,
                        "oppo_elo": be if mover == chess.WHITE else we,
                        "clock_before": clock[mover],
                        "result_stm": res_w if mover == chess.WHITE else 1 - res_w,
                    })
                c = nxt.clock()
                if c is not None:
                    clock[mover] = c
                node = nxt
                ply += 1
            gid += 1
    return recs, gid


def ece(pred, hit, bins=10):
    pred, hit = np.asarray(pred), np.asarray(hit)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(pred, edges) - 1, 0, bins - 1)
    total, err, table = len(pred), 0.0, []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        err += m.sum() / total * abs(pred[m].mean() - hit[m].mean())
        table.append((edges[b], edges[b + 1], int(m.sum()), pred[m].mean(), hit[m].mean()))
    return err, table


def soft_logloss(p, y):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def elo_expect(self_elo, oppo_elo):
    return 1 / (1 + 10 ** ((oppo_elo - self_elo) / 400))


def probe_calibration(maia, recs):
    t = time.perf_counter()
    outs = maia.predict([r["board"] for r in recs], [r["self_elo"] for r in recs],
                        [r["oppo_elo"] for r in recs])
    print(f"Maia inference on {len(recs)} positions: {time.perf_counter() - t:.0f}s")

    groups = defaultdict(lambda: {"n": 0, "top1": 0, "nll": 0.0})
    all_pred, all_hit = [], []
    vh_pred, vh_y, elo_pred = [], [], []
    for r, o in zip(recs, outs):
        p = dict(zip(o.moves, o.probs))
        p_played = max(p.get(r["played"], 0.0), 1e-9)
        top1 = int(o.moves[0] == r["played"])
        keys = ["all", "band " + band((r["self_elo"] + r["oppo_elo"]) / 2),
                "clock <30s" if r["clock_before"] < 30 else "clock >=30s"]
        for k in keys:
            g = groups[k]
            g["n"] += 1
            g["top1"] += top1
            g["nll"] += -math.log(p_played)
        for m, q in zip(o.moves, o.probs):
            if q >= 0.01:
                all_pred.append(q)
                all_hit.append(int(m == r["played"]))
        w, d, _l = o.wdl
        vh_pred.append(w + 0.5 * d)
        vh_y.append(r["result_stm"])
        elo_pred.append(elo_expect(r["self_elo"], r["oppo_elo"]))

    print("\n-- 1. Maia move prediction (positions from move 11 on)")
    print(f"{'group':18s} {'n':>7s} {'top-1':>7s} {'log loss':>9s}")
    for k in sorted(groups, key=lambda x: (x != "all", x)):
        g = groups[k]
        print(f"{k:18s} {g['n']:7d} {g['top1'] / g['n']:7.3f} {g['nll'] / g['n']:9.3f}")
    e, table = ece(all_pred, all_hit)
    print(f"\nCalibration over all legal moves with p>=0.01: ECE {e:.4f}")
    print(f"{'bin':>11s} {'n':>8s} {'mean p':>7s} {'freq':>7s}")
    for lo, hi, n, mp, fr in table:
        print(f"{lo:.1f}-{hi:.1f}    {n:8d} {mp:7.3f} {fr:7.3f}")

    print("\n-- 2. Outcome prediction (expected score for the side to move; soft-label log loss)")
    print(f"ratings only (Elo formula): {soft_logloss(elo_pred, vh_y):.4f}")
    print(f"Maia value head:            {soft_logloss(vh_pred, vh_y):.4f}")
    e2, table2 = ece(vh_pred, vh_y)
    print(f"Maia value head ECE vs realised score: {e2:.4f}")
    for lo, hi, n, mp, fr in table2:
        print(f"  {lo:.1f}-{hi:.1f}  n={n:7d}  predicted {mp:.3f}  realised {fr:.3f}")


def expected_score_after(board_after_reply, maia_out):
    """Expected score for the side to move in board_after_reply."""
    if board_after_reply.is_game_over():
        res = board_after_reply.result(claim_draw=True)
        if res == "1/2-1/2":
            return 0.5
        # side to move has been mated
        return 0.0
    w, d, _ = maia_out.wdl
    return w + 0.5 * d


def preview_rank(maia, board, cands, self_elo, oppo_elo, mass=0.95):
    """value(c) = sum_r P(r | board+c, oppo_elo) * E[score | board+c+r] (Maia value head)."""
    vals = {}
    after = []
    for move, _cp in cands:
        b1 = board.copy()
        b1.push(move)
        after.append((move, b1))
    live = [(m, b1) for m, b1 in after if not b1.is_game_over()]
    for m, b1 in after:
        if b1.is_game_over():
            vals[m] = 1.0 if b1.is_checkmate() else 0.5
    if not live:
        return vals
    reply_outs = maia.predict([b1 for _, b1 in live], oppo_elo, self_elo)
    leaves, owners = [], []
    for (m, b1), ro in zip(live, reply_outs):
        cum = 0.0
        for r, p in zip(ro.moves, ro.probs):
            b2 = b1.copy()
            b2.push(r)
            leaves.append(b2)
            owners.append((m, p))
            cum += p
            if cum >= mass:
                break
    leaf_outs = maia.predict(leaves, self_elo, oppo_elo)
    num, den = defaultdict(float), defaultdict(float)
    for (m, p), b2, lo in zip(owners, leaves, leaf_outs):
        num[m] += p * expected_score_after(b2, lo)
        den[m] += p
    for m in num:
        vals[m] = num[m] / den[m]
    return vals


def probe_headroom(maia, recs, n_positions, margin, depth, cache_path, time_cap=3.0):
    by_game = defaultdict(list)
    for r in recs:
        if r["clock_before"] >= 30:
            by_game[r["game"]].append(r)
    rng = random.Random(0)
    games = sorted(by_game)
    rng.shuffle(games)
    picks = [rng.choice(by_game[g]) for g in games[:n_positions]]

    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    eng = open_stockfish(threads=8, hash_mb=512)
    t = time.perf_counter()
    stats = defaultdict(int)
    cp_losses = []
    examples = []
    for i, r in enumerate(picks, 1):
        if i % 25 == 0:
            print(f"  ...{i}/{len(picks)} positions, {time.perf_counter() - t:.0f}s", flush=True)
            cache_path.write_text(json.dumps(cache))
        b = r["board"]
        key = f"{b.fen()}|d{depth}"
        if key not in cache:
            cache[key] = [(m.uci(), cp) for m, cp in
                          candidates(eng, b, multipv=10, depth=depth, time_limit=time_cap)]
        cands = [(chess.Move.from_uci(m), cp) for m, cp in cache[key]]
        if not cands:
            continue
        best = cands[0][1]
        stats["positions"] += 1
        if abs(best) >= 300:
            stats["decided (|eval|>=300cp)"] += 1
            continue
        near = [(m, cp) for m, cp in cands if best - cp <= margin]
        stats["balanced (|eval|<300cp)"] += 1
        if len(near) < 2:
            continue
        stats[f"balanced with 2+ moves within {margin}cp"] += 1
        vals = preview_rank(maia, b, near, r["self_elo"], r["oppo_elo"])
        pick = max(vals, key=vals.get)
        if pick != near[0][0]:
            stats["preview pick differs from Stockfish top"] += 1
            loss = best - dict(near)[pick]
            cp_losses.append(loss)
            if len(examples) < 5:
                examples.append((b.fen(), r["self_elo"], r["oppo_elo"], b.san(near[0][0]),
                                 b.san(pick), loss, vals[near[0][0]], vals[pick]))
    eng.quit()
    cache_path.write_text(json.dumps(cache))
    print(f"\n-- 3. Headroom ({len(picks)} positions, one per game, clock >=30s, "
          f"Stockfish depth {depth}, {time.perf_counter() - t:.0f}s)")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if cp_losses:
        print(f"  cp given up when preview differs: mean {np.mean(cp_losses):.0f}, "
              f"median {np.median(cp_losses):.0f}")
    for fen, se, oe, sf, pk, loss, vsf, vpk in examples:
        print(f"  e.g. {fen}  ({se} vs {oe}): Stockfish {sf} (score {vsf:.3f}) vs preview {pk} "
              f"(score {vpk:.3f}, -{loss}cp)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--max-positions", type=int, default=60000)
    ap.add_argument("--headroom-positions", type=int, default=400)
    ap.add_argument("--margin", type=int, default=50)
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--headroom-only", action="store_true", help="skip probes 1 and 2")
    ap.add_argument("--time-cap", type=float, default=3.0, help="max seconds of Stockfish per position")
    args = ap.parse_args()

    recs, n_games = load_positions(args.pgn)
    print(f"{n_games} games, {len(recs)} positions from move 11 on")
    rng = random.Random(0)
    calib = recs if len(recs) <= args.max_positions else rng.sample(recs, args.max_positions)
    maia = Maia3(args.model)
    print(f"model {args.model}")
    if not args.headroom_only:
        probe_calibration(maia, calib)
    cache = Path(args.pgn).with_suffix(f".sf_d{args.depth}_t{args.time_cap:g}.json")
    probe_headroom(maia, recs, args.headroom_positions, args.margin, args.depth, cache, args.time_cap)


if __name__ == "__main__":
    main()
