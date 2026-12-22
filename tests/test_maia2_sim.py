"""Check practical.maia2_sim against the reference Maia-2 code, and time play-outs.

Run: python tests/test_maia2_sim.py
"""
import random
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maia2 import inference  # noqa: E402
from maia2.utils import board_to_tensor  # noqa: E402
from practical.maia2_sim import Maia2, play_out  # noqa: E402


def random_boards(n, rng):
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(1, 90)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        if not b.is_game_over():
            out.append(b)
    return out


def main():
    rng = random.Random(3)
    boards = random_boards(80, rng)
    for b in boards:
        fb = chess.Board(b.fen())  # reference semantics: board rebuilt from FEN, as in Maia-2 training
        ref = board_to_tensor(fb.mirror() if fb.turn == chess.BLACK else fb).numpy()
        assert np.array_equal(Maia2.encode(b), ref), b.fen()
    print("encoding: OK on", len(boards), "positions")

    m = Maia2()
    prepared = inference.prepare()
    worst = 0.0
    elos = [(rng.choice([900, 1300, 1650, 2100]), rng.choice([1000, 1500, 1900])) for _ in boards]
    mine = m.policy(boards, [e[0] for e in elos], [e[1] for e in elos])
    for b, (se, oe), (moves, p) in zip(boards, elos, mine):
        ref, _ = inference.inference_each(m.model, prepared, b.fen(), se, oe)
        for mv, q in zip(moves, p):
            worst = max(worst, abs(ref[mv.uci()] - q))  # reference rounds to 4 decimals
    print(f"policy vs reference: max abs difference {worst:.2e} (reference rounded to 1e-4)")
    assert worst < 1e-3

    starts = boards[:16] * 32  # 512 games
    t = time.perf_counter()
    res = play_out(m, starts, [1500] * len(starts), [1500] * len(starts), np.random.default_rng(0))
    dt = time.perf_counter() - t
    done = [r for r, _, _ in res if r is not None]
    plies = np.mean([p for _, p, _ in res])
    print(f"play-outs: {len(starts)} games in {dt:.1f}s, {len(done)} finished, mean {plies:.0f} plies")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
