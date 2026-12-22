"""Does the practical pick score better than Stockfish's top move? Paired test on real positions.

Stages (each resumable; results are appended to files in the run folder):

  rank      Sample one random position per game (move 11 on, side to move has >= 30 s),
            with the players' real ratings, and run the ranker (Maia-3 + Stockfish).
  simulate  For positions where the pick differs from Stockfish's #1, play each of the
            two moves and finish the game --rollouts times with Maia-2 playing both
            sides at the real ratings. Maia-2 is a different model from Maia-3 (which
            chose the pick). Games hitting the ply cap are adjudicated by Stockfish.
  report    Paired comparison, distribution, breakdowns, and the real-game check.

Usage:
  python scripts/eval_pick_vs_sf.py --positions 1000 --rollouts 100        (all stages)
  python scripts/eval_pick_vs_sf.py --stage report
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practical.engine import open_stockfish  # noqa: E402
from practical.games import load_positions  # noqa: E402
from practical.paths import DATA  # noqa: E402

DEFAULT_PGN = DATA / "phase1" / "blitz_2026-11_sample.pgn"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict]):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- stage 1: rank
def stage_rank(args, run: Path):
    from practical.maia import Maia3
    from practical.ranker import Settings, rank

    out = run / "positions.jsonl"
    done = {r["id"] for r in read_jsonl(out)}
    recs, n_games = load_positions(args.pgn)
    by_game: dict[int, list] = {}
    for r in recs:
        if r["clock_before"] >= 30 and not r["board"].is_game_over():
            by_game.setdefault(r["game"], []).append(r)
    rng = random.Random(args.seed)
    games = sorted(by_game)
    rng.shuffle(games)
    picks = [(g, rng.choice(by_game[g])) for g in games[:args.positions]]
    todo = [(g, r) for g, r in picks if f"g{g}" not in done]
    print(f"rank: {len(picks)} positions sampled from {n_games} games; {len(todo)} to rank", flush=True)
    if not todo:
        return

    maia = Maia3(args.maia3)
    eng = open_stockfish(threads=8, hash_mb=512)
    s0 = Settings(multipv=args.multipv, depth=args.depth, time_cap=args.time_cap,
                  margin=args.margin, leaf_engine=False)
    t = time.perf_counter()
    buf = []
    for k, (g, r) in enumerate(todo, 1):
        b = r["board"]
        s = Settings(**{**s0.__dict__, "self_elo": r["self_elo"], "oppo_elo": r["oppo_elo"]})
        res = rank(b, maia, eng, s)
        root = maia.predict([b], r["self_elo"], r["oppo_elo"])[0]
        sf1, pick = res["sf_pick"], res["pick"]
        buf.append({
            "id": f"g{g}", "game": g, "ply": r["ply"],
            "moves": [m.uci() for m in b.move_stack], "fen": b.fen(),
            "you": "w" if b.turn == chess.WHITE else "b",
            "self_elo": r["self_elo"], "oppo_elo": r["oppo_elo"], "clock": r["clock_before"],
            "result_stm": r["result_stm"], "played": r["played"].uci(),
            "root_score": root.wdl[0] + 0.5 * root.wdl[1],
            "best_cp": res["candidates"][0].cp,
            "sf1": sf1.move.uci(), "sf1_san": sf1.san, "sf1_cp": sf1.cp, "sf1_value": sf1.value,
            "pick": pick.move.uci(), "pick_san": pick.san, "pick_cp": pick.cp, "pick_value": pick.value,
            "n_eligible": sum(c.eligible for c in res["candidates"]),
            "differ": pick.move != sf1.move,
        })
        if k % 25 == 0 or k == len(todo):
            append_jsonl(out, buf)
            buf = []
            el = time.perf_counter() - t
            print(f"  ranked {k}/{len(todo)}  ({el:.0f}s, ~{el / k * (len(todo) - k) / 60:.0f} min left)", flush=True)
    eng.quit()


# ---------------------------------------------------------------- stage 2: simulate
def adjudicate(eng, board: chess.Board) -> float:
    """Score for White of an unfinished play-out: Stockfish eval beyond +-300cp decides, else draw."""
    info = eng.analyse(board, chess.engine.Limit(depth=12, time=0.5))
    cp = info["score"].white().score(mate_score=10000)
    return 1.0 if cp > 300 else 0.0 if cp < -300 else 0.5


def stage_simulate(args, run: Path):
    from practical.maia2_sim import Maia2, play_out

    out = run / "sims.jsonl"
    done = {r["id"] for r in read_jsonl(out)}
    todo = [p for p in read_jsonl(run / "positions.jsonl") if p["differ"] and p["id"] not in done]
    print(f"simulate: {len(todo)} positions where the pick differs, {args.rollouts} games per move", flush=True)
    if not todo:
        return
    m2 = Maia2()
    eng = open_stockfish(threads=8, hash_mb=256)
    rng = np.random.default_rng(args.seed)
    t = time.perf_counter()
    for s in range(0, len(todo), args.chunk):
        chunk = todo[s:s + args.chunk]
        starts, we, be, owner = [], [], [], []
        for p in chunk:
            base = chess.Board()
            for u in p["moves"]:
                base.push_uci(u)
            w_elo, b_elo = (p["self_elo"], p["oppo_elo"]) if p["you"] == "w" else (p["oppo_elo"], p["self_elo"])
            for which in ("sf1", "pick"):
                b1 = base.copy(stack=False)
                b1.push_uci(p[which])
                for _ in range(args.rollouts):
                    starts.append(b1)
                    we.append(w_elo)
                    be.append(b_elo)
                    owner.append((p["id"], which))
        results = play_out(m2, starts, we, be, rng, max_plies=args.max_plies)
        agg: dict = {}
        for (pid, which), (res_w, plies, final) in zip(owner, results):
            adj = res_w is None
            if adj:
                res_w = adjudicate(eng, final)
            a = agg.setdefault(pid, {}).setdefault(which, {"w": 0, "d": 0, "l": 0, "adjudicated": 0, "plies": 0})
            p = next(x for x in chunk if x["id"] == pid)
            score = res_w if p["you"] == "w" else 1 - res_w
            a["w" if score == 1 else "l" if score == 0 else "d"] += 1
            a["adjudicated"] += adj
            a["plies"] += plies
        rows = []
        for p in chunk:
            row = {"id": p["id"]}
            for which in ("sf1", "pick"):
                a = agg[p["id"]][which]
                n = a["w"] + a["d"] + a["l"]
                row[which] = {**a, "n": n, "score": (a["w"] + 0.5 * a["d"]) / n, "plies": a["plies"] / n}
            rows.append(row)
        append_jsonl(out, rows)
        el = time.perf_counter() - t
        k = min(s + args.chunk, len(todo))
        print(f"  simulated {k}/{len(todo)}  ({el:.0f}s, ~{el / k * (len(todo) - k) / 60:.0f} min left)", flush=True)
    eng.quit()


# ---------------------------------------------------------------- stage 3: report
def boot_ci(x: np.ndarray, rng, n=4000, q=(2.5, 97.5)):
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return tuple(float(v) for v in np.percentile(means, q))


def band(elo):
    return "<1200" if elo < 1200 else "1200-1599" if elo < 1600 else "1600-1999" if elo < 2000 else "2000+"


def stage_report(args, run: Path):
    pos = read_jsonl(run / "positions.jsonl")
    sims = {r["id"]: r for r in read_jsonl(run / "sims.jsonl")}
    rng = np.random.default_rng(0)
    if not pos:
        print("no positions yet")
        return
    differ = [p for p in pos if p["differ"]]
    paired = [(p, sims[p["id"]]) for p in differ if p["id"] in sims]
    summary = {"run": run.name, "positions": len(pos), "differ": len(differ), "simulated": len(paired),
               "settings": json.loads((run / "settings.json").read_text()) if (run / "settings.json").exists() else {}}
    print(f"\nPositions ranked: {len(pos)}. Pick differs from Stockfish #1 in {len(differ)} "
          f"({len(differ) / len(pos):.1%}). Simulated: {len(paired)}.")
    if not paired:
        (run / "summary.json").write_text(json.dumps(summary, indent=1))
        return

    d = np.array([s["pick"]["score"] - s["sf1"]["score"] for _, s in paired])
    sf_sc = np.array([s["sf1"]["score"] for _, s in paired])
    pk_sc = np.array([s["pick"]["score"] for _, s in paired])
    pred = np.array([p["pick_value"] - p["sf1_value"] for p, _ in paired])
    n_roll = int(np.median([s["sf1"]["n"] for _, s in paired]))
    # noise in one position's difference from finite play-outs alone
    noise_sd = float(np.sqrt(np.mean([s["sf1"]["score"] * (1 - s["sf1"]["score"]) / s["sf1"]["n"]
                                      + s["pick"]["score"] * (1 - s["pick"]["score"]) / s["pick"]["n"]
                                      for _, s in paired])))
    lo, hi = boot_ci(d, rng)
    tot = {w: {k: sum(s[w][k] for _, s in paired) for k in ("w", "d", "l", "adjudicated")} for w in ("sf1", "pick")}

    print(f"\n== Simulated games (Maia-2 plays both sides, {n_roll} games per move per position)")
    print(f"Mean score after Stockfish #1: {sf_sc.mean():.3f}")
    print(f"Mean score after the pick:     {pk_sc.mean():.3f}")
    print(f"Pick minus Stockfish #1:       {d.mean() * 100:+.2f} points per 100 games "
          f"(95% CI {lo * 100:+.2f} to {hi * 100:+.2f}, bootstrap over positions)")
    print(f"Pick better in {np.mean(d > 0):.0%} of positions, worse in {np.mean(d < 0):.0%}, equal in {np.mean(d == 0):.0%}")
    print(f"Spread of per-position differences: sd {d.std() * 100:.1f} points; "
          f"play-out noise alone would give about {noise_sd * 100:.1f}")
    print(f"Effect over all positions (zero where they agree): {d.mean() * len(differ) / len(pos) * 100:+.2f} points per 100 games")
    for w in ("sf1", "pick"):
        t = tot[w]
        n = t["w"] + t["d"] + t["l"]
        print(f"  {'Stockfish #1' if w == 'sf1' else 'Pick':13s} W {t['w'] / n:.1%}  D {t['d'] / n:.1%}  L {t['l'] / n:.1%}  "
              f"(adjudicated {t['adjudicated'] / n:.1%})")
    print(f"Maia-3 predicted gain: mean {pred.mean() * 100:+.2f} points; "
          f"correlation with simulated gain r = {np.corrcoef(pred, d)[0, 1]:.2f}")

    hist_edges = np.arange(-0.4, 0.4001, 0.05)
    hist, _ = np.histogram(np.clip(d, -0.3999, 0.3999), bins=hist_edges)
    summary.update({
        "rollouts": n_roll, "mean_diff": float(d.mean()), "ci": [lo, hi],
        "mean_sf1": float(sf_sc.mean()), "mean_pick": float(pk_sc.mean()),
        "share_better": float(np.mean(d > 0)), "share_worse": float(np.mean(d < 0)),
        "sd_diff": float(d.std()), "noise_sd": noise_sd,
        "overall_effect": float(d.mean() * len(differ) / len(pos)),
        "wdl": tot, "pred_mean": float(pred.mean()), "pred_corr": float(np.corrcoef(pred, d)[0, 1]),
        "hist": {"edges": hist_edges.round(3).tolist(), "counts": hist.tolist()},
        "per_position": [{"id": p["id"], "fen": p["fen"], "moves": p["moves"], "self_elo": p["self_elo"],
                          "oppo_elo": p["oppo_elo"], "sf1": p["sf1_san"], "pick": p["pick_san"],
                          "cp_given": p["sf1_cp"] - p["pick_cp"], "best_cp": p["best_cp"],
                          "pred": p["pick_value"] - p["sf1_value"],
                          "sf1_score": s["sf1"]["score"], "pick_score": s["pick"]["score"]} for p, s in paired],
    })

    def group(name, keyfn, order=None):
        groups: dict = {}
        for (p, s), di in zip(paired, d):
            groups.setdefault(keyfn(p), []).append(di)
        rows = []
        print(f"\nBy {name}:")
        for k in (order or sorted(groups)):
            if k not in groups:
                continue
            x = np.array(groups[k])
            a, b = boot_ci(x, rng)
            rows.append({"group": k, "n": len(x), "mean": float(x.mean()), "ci": [a, b]})
            print(f"  {k:16s} n={len(x):4d}  {x.mean() * 100:+6.2f} points  (95% CI {a * 100:+.2f} to {b * 100:+.2f})")
        return rows

    summary["by_band"] = group("rating band (average of both players)",
                               lambda p: band((p["self_elo"] + p["oppo_elo"]) / 2),
                               ["<1200", "1200-1599", "1600-1999", "2000+"])
    summary["by_eval"] = group("position (Stockfish eval for the side to move)",
                               lambda p: "losing <=-300" if p["best_cp"] <= -300 else "worse -300..-100" if p["best_cp"] < -100
                               else "balanced +-100" if p["best_cp"] <= 100 else "better 100..300" if p["best_cp"] < 300 else "winning >=300",
                               ["losing <=-300", "worse -300..-100", "balanced +-100", "better 100..300", "winning >=300"])
    cut = np.percentile(pred, [33.3, 66.7])
    summary["by_pred"] = group("Maia-3's predicted gain (thirds)",
                               lambda p: "low" if p["pick_value"] - p["sf1_value"] <= cut[0] else
                               "middle" if p["pick_value"] - p["sf1_value"] <= cut[1] else "high",
                               ["low", "middle", "high"])

    # Simulator sanity: play-outs must still depend on the position, or they cannot detect anything.
    print("\n== Simulator check: score after Stockfish #1 should rise with Stockfish's evaluation")
    buckets = [("<= -300", -1e9, -300), ("-300..-100", -300, -100), ("-100..100", -100, 100),
               ("100..300", 100, 300), (">= 300", 300, 1e9)]
    sanity = []
    for name, lo_cp, hi_cp in buckets:  # half-open (lo, hi], with the lowest bucket closed below
        sel = [(p, s) for p, s in paired if lo_cp < p["sf1_cp"] <= hi_cp]
        if not sel:
            continue
        sim = float(np.mean([s["sf1"]["score"] for _, s in sel]))
        real_res = float(np.mean([p["result_stm"] for p, _ in sel]))
        sanity.append({"bucket": name, "n": len(sel), "sim": sim, "real": real_res})
        print(f"  eval {name:11s} n={len(sel):4d}  simulated {sim:.3f}   real game result {real_res:.3f}")
    r_real = float(np.corrcoef(sf_sc, [p["result_stm"] for p, _ in paired])[0, 1])
    r_root = float(np.corrcoef(sf_sc, [p["root_score"] for p, _ in paired])[0, 1])
    print(f"  correlation of simulated score with the real result r = {r_real:.2f}, with Maia-3's expectation r = {r_root:.2f}")
    summary["sanity"] = {"by_eval": sanity, "r_real": r_real, "r_root": r_root}

    # Real games: what happened when the player actually chose one of the two moves.
    print("\n== Real games (confounded: players chose these moves for their own reasons)")
    real = {}
    for which in ("sf1", "pick"):
        sel = [p for p in differ if p["played"] == p[which]]
        if sel:
            res = np.array([p["result_stm"] for p in sel])
            base = np.array([p["root_score"] for p in sel])
            a, b = boot_ci(res - base, rng)
            real[which] = {"n": len(sel), "score": float(res.mean()), "vs_expected": float((res - base).mean()), "ci": [a, b]}
            print(f"  played {'Stockfish #1' if which == 'sf1' else 'the pick':13s} n={len(sel):4d}  actual score {res.mean():.3f}  "
                  f"vs Maia-3 expectation {(res - base).mean() * 100:+.1f} points (95% CI {a * 100:+.1f} to {b * 100:+.1f})")
    other = [p for p in differ if p["played"] not in (p["sf1"], p["pick"])]
    print(f"  played something else: n={len(other)}")
    summary["real"] = real
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nsummary written to {run / 'summary.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "rank", "simulate", "report"], default="all")
    ap.add_argument("--run", default="blitz_2026-11", help="run folder name under data/eval")
    ap.add_argument("--pgn", default=str(DEFAULT_PGN))
    ap.add_argument("--positions", type=int, default=1000, help="x: positions to sample, one per game")
    ap.add_argument("--rollouts", type=int, default=100, help="simulated games per move per position")
    ap.add_argument("--maia3", default="maia3-5m")
    ap.add_argument("--margin", type=int, default=50)
    ap.add_argument("--multipv", type=int, default=8)
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--time-cap", type=float, default=1.5)
    ap.add_argument("--max-plies", type=int, default=160)
    ap.add_argument("--chunk", type=int, default=8, help="positions simulated together")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = DATA / "eval" / args.run
    run.mkdir(parents=True, exist_ok=True)
    settings_path = run / "settings.json"
    if not settings_path.exists():
        settings_path.write_text(json.dumps({k: v for k, v in vars(args).items() if k != "stage"}, indent=1))
    if args.stage in ("all", "rank"):
        stage_rank(args, run)
    if args.stage in ("all", "simulate"):
        stage_simulate(args, run)
    if args.stage in ("all", "report"):
        stage_report(args, run)


if __name__ == "__main__":
    main()
