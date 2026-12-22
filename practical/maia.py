"""Thin wrapper around the Maia-3 inference code (AGPL-3.0, github.com/CSSLab/maia3).

Gives the full legal-move distribution and the value head's win/draw/loss for a
batch of positions, instead of going through the UCI protocol.

Maia-3 conventions (from maia3/uci.py and maia3/dataset.py):
- The board is mirrored when Black is to move; move indices are in that frame.
- Inputs are piece placement for the current position plus up to 7 earlier ones.
  With no history, the current position is repeated.
- Released models take no clock input (include_time_info=False).
- Value logits are [loss, draw, win] for the side to move.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import chess
import numpy as np
import torch
from torch.amp import autocast

from maia3.dataset import get_historical_tokens
from maia3.uci import load_model, parse_args
from maia3.model_registry import resolve_checkpoint_path
from maia3.utils import get_all_possible_moves, mirror_move


@dataclass
class MaiaOutput:
    moves: list[chess.Move]  # legal moves, sorted by probability (descending)
    probs: list[float]       # matching probabilities, summing to 1
    wdl: tuple[float, float, float]  # (win, draw, loss) for the side to move


class Maia3:
    def __init__(self, model: str = "maia3-5m", device: str | None = None, use_amp: bool = True):
        args = ["--model", model]
        if device:
            args += ["--device", device]
        if not use_amp:
            args += ["--no-use-amp"]
        self.cfg = parse_args(args)
        try:  # use the cached checkpoint without a network round trip when possible
            self.cfg.checkpoint_path = resolve_checkpoint_path(self.cfg.model_spec,
                                                               local_files_only=True)
        except Exception:
            self.cfg.checkpoint_path = resolve_checkpoint_path(self.cfg.model_spec)
        self.model = load_model(self.cfg)
        self.device = self.cfg.device
        self.history_len = self.cfg.history
        all_moves = get_all_possible_moves()
        self.move_to_idx = {m: i for i, m in enumerate(all_moves)}
        self.idx_to_move = all_moves

    @staticmethod
    def _tokenize(board: chess.Board) -> torch.Tensor:
        """Same encoding as maia3.dataset.tokenize_board, built from bitboards (much faster)."""
        b = board.mirror() if board.turn == chess.BLACK else board
        arr = np.zeros((64, 12), dtype=np.float32)
        for color, offset in ((chess.WHITE, 0), (chess.BLACK, 6)):
            for pt in range(1, 7):
                sq = list(chess.SquareSet(b.pieces_mask(pt, color)))
                if sq:
                    arr[sq, pt - 1 + offset] = 1.0
        return torch.from_numpy(arr)

    def tokens(self, board: chess.Board, use_history: bool = True) -> torch.Tensor:
        """Tokens for `board`, using its move stack as history when available."""
        toks = [self._tokenize(board)]
        if use_history and board.move_stack:
            b = board.copy()
            while len(toks) < self.history_len and b.move_stack:
                b.pop()
                toks.append(self._tokenize(b))
        hist = deque(reversed(toks))  # oldest first, as maia3 expects
        return get_historical_tokens(hist, self.cfg, base=0.0, inc=0.0,
                                     clk_left_before=0.0, clk_ponder=0.0)

    def _legal(self, board: chess.Board) -> tuple[list[chess.Move], list[int]]:
        moves, idxs = [], []
        black = board.turn == chess.BLACK
        for m in board.legal_moves:
            uci = m.uci()
            i = self.move_to_idx.get(mirror_move(uci) if black else uci)
            if i is not None:
                moves.append(m)
                idxs.append(i)
        return moves, idxs

    @torch.no_grad()
    def predict(self, boards: list[chess.Board], self_elo: list[int] | int,
                oppo_elo: list[int] | int, use_history: bool = True,
                batch_size: int = 256) -> list[MaiaOutput]:
        """self_elo is the rating of the side to move in each board."""
        n = len(boards)
        if isinstance(self_elo, int):
            self_elo = [self_elo] * n
        if isinstance(oppo_elo, int):
            oppo_elo = [oppo_elo] * n
        out: list[MaiaOutput] = []
        amp = self.cfg.use_amp and str(self.device).startswith("cuda")
        for s in range(0, n, batch_size):
            chunk = boards[s:s + batch_size]
            toks = torch.stack([self.tokens(b, use_history) for b in chunk]).to(self.device)
            se = torch.tensor(self_elo[s:s + batch_size], dtype=torch.long, device=self.device)
            oe = torch.tensor(oppo_elo[s:s + batch_size], dtype=torch.long, device=self.device)
            with autocast("cuda", enabled=amp):
                logits_move, logits_value, _ = self.model(toks, se, oe)
            # One transfer per batch; per-move work happens on the CPU (no GPU syncs).
            logits_np = logits_move.float().cpu().numpy()
            wdl_all = torch.softmax(logits_value.float(), dim=-1).cpu().numpy()  # [loss, draw, win]
            for i, b in enumerate(chunk):
                moves, idxs = self._legal(b)
                if not moves:
                    out.append(MaiaOutput([], [], (0.0, 1.0, 0.0)))
                    continue
                z = logits_np[i, idxs].astype(np.float64)
                p = np.exp(z - z.max())
                p /= p.sum()
                order = np.argsort(-p, kind="stable")
                loss, draw, win = (float(x) for x in wdl_all[i])
                out.append(MaiaOutput([moves[j] for j in order], [float(p[j]) for j in order],
                                      (win, draw, loss)))
        return out
