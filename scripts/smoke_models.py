"""Phase 1 smoke test: do Maia-3 and Stockfish run here, and how fast?

Usage:
  python scripts/smoke_models.py [--models maia3-5m maia3-23m maia3-79m]
"""
import argparse
import sys
import time
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practical.engine import candidates, open_stockfish  # noqa: E402
from practical.maia import Maia3  # noqa: E402

# Italian Game after 1.e4 e5 2.Nf3 Nc6 3.Bc4 Bc5 4.c3 Nf6 5.d3 d6 6.O-O O-O
OPENING = "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8".split()
# A sharper middlegame (Najdorf English Attack type position)
MIDDLEGAME = "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3 f8e7 d1d2 e8g8 e1c1 b8d7 g2g4 b7b5".split()


def board_from(moves):
    b = chess.Board()
    for m in moves:
        b.push_uci(m)
    return b


def tvd(a, b):
    pa = dict(zip(a.moves, a.probs))
    pb = dict(zip(b.moves, b.probs))
    return 0.5 * sum(abs(pa.get(m, 0) - pb.get(m, 0)) for m in set(pa) | set(pb))


def fmt_top(board, out, k=5):
    return ", ".join(f"{board.san(m)} {p:.2f}" for m, p in zip(out.moves[:k], out.probs[:k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["maia3-5m", "maia3-23m", "maia3-79m"])
    args = ap.parse_args()

    print(f"torch {torch.__version__}, CUDA available {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU {torch.cuda.get_device_name(0)}")

    boards = {"opening": board_from(OPENING), "middlegame": board_from(MIDDLEGAME)}

    for name in args.models:
        print(f"\n=== {name}")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        maia = Maia3(name)
        print(f"load {time.perf_counter() - t:.1f}s on {maia.device}")

        b = boards["middlegame"]
        maia.predict([b], 1500, 1500)  # warm-up
        t = time.perf_counter()
        for _ in range(20):
            maia.predict([b], 1500, 1500)
        print(f"single position: {(time.perf_counter() - t) / 20 * 1000:.1f} ms")
        batch = [b] * 256
        t = time.perf_counter()
        maia.predict(batch, 1500, 1500, batch_size=256)
        dt = time.perf_counter() - t
        print(f"batch of 256: {dt * 1000:.0f} ms ({256 / dt:.0f} positions/s, incl. python move decoding)")
        if torch.cuda.is_available():
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

        for label, bd in boards.items():
            for elo in (1200, 1600, 2000):
                o = maia.predict([bd], elo, elo)[0]
                w, d, l = o.wdl
                print(f"  {label:10s} elo {elo}: {fmt_top(bd, o)} | WDL(stm) {w:.2f}/{d:.2f}/{l:.2f}")
            with_h = maia.predict([bd], 1600, 1600, use_history=True)[0]
            no_h = maia.predict([bd], 1600, 1600, use_history=False)[0]
            print(f"  {label:10s} history vs none at 1600: total variation distance {tvd(with_h, no_h):.3f}")
        del maia
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== Stockfish")
    eng = open_stockfish(threads=8, hash_mb=512)
    for label, bd in boards.items():
        for depth in (14, 16, 18, 20):
            eng.protocol.send_line("ucinewgame")
            t = time.perf_counter()
            cands = candidates(eng, bd, multipv=10, depth=depth)
            dt = time.perf_counter() - t
            top = ", ".join(f"{bd.san(m)} {cp:+d}" for m, cp in cands[:5])
            print(f"  {label:10s} multipv 10, depth {depth}: {dt:.2f}s | {top}")
    eng.quit()


if __name__ == "__main__":
    main()
