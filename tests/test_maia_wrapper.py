"""Check practical.maia against the reference Maia-3 code.

1. The fast tokenizer matches maia3.dataset.tokenize_board on random positions.
2. Move probabilities match the reference UCI engine class (with --use-uci-history)
   on random game positions, at several ratings.

Run: python tests/test_maia_wrapper.py   (needs the GPU or CPU model; uses maia3-5m)
"""
import random
import sys
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maia3.dataset import tokenize_board  # noqa: E402
from maia3.uci import Maia3UCIEngine  # noqa: E402
from practical.maia import Maia3  # noqa: E402


def random_game_boards(n, rng):
    boards = []
    while len(boards) < n:
        b = chess.Board()
        for _ in range(rng.randint(1, 80)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over():
            boards.append(b)
    return boards


def main():
    rng = random.Random(1)
    boards = random_game_boards(60, rng)

    for b in boards:
        assert torch.equal(Maia3._tokenize(b), tokenize_board(b)), b.fen()
    print("tokenizer: OK on", len(boards), "positions")

    maia = Maia3("maia3-5m", use_amp=False)
    ref = Maia3UCIEngine(maia.cfg)
    ref.cfg.use_uci_history = True
    ref.cfg.multipv = 500
    ref.multipv = 20
    ref.model = maia.model

    worst = 0.0
    for b in boards:
        elo_s, elo_o = rng.choice([800, 1500, 2200]), rng.choice([900, 1600, 2400])
        ref.self_elo, ref.oppo_elo = elo_s, elo_o
        ref.cmd_position("position startpos moves " + " ".join(m.uci() for m in b.move_stack))
        _, top = ref.score_moves()
        mine = maia.predict([b], elo_s, elo_o)[0]
        pm = dict(zip(mine.moves, mine.probs))
        for item in top:
            worst = max(worst, abs(item["policy"] - pm[item["move"]]))
        assert top[0]["move"] == mine.moves[0] or abs(top[0]["policy"] - mine.probs[0]) < 1e-4
    print(f"move probabilities vs reference engine: max abs difference {worst:.2e}")
    assert worst < 1e-4


if __name__ == "__main__":
    main()
