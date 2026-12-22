"""Maia-2 (MIT, github.com/CSSLab/maia2) as a batched human-move sampler for simulated games.

Used to play out games in evaluation. It is a different model from Maia-3, which
chooses the practical pick, so the evaluation does not grade Maia-3 with itself.
Both are trained on Lichess games, so they are not fully independent.

Maia-2 conventions (maia2/inference.py, maia2/utils.py): one position, no history;
the board is mirrored when Black is to move, and moves are in that frame; ratings
are bucketed into 100-point bins from <1100 to >=2000.
"""
from __future__ import annotations

import chess
import numpy as np
import torch

from maia2 import model as m2model
from maia2.utils import create_elo_dict, get_all_possible_moves, map_to_category, mirror_move

from .paths import LOCAL

MODEL_DIR = LOCAL / "models" / "maia2"


class Maia2:
    def __init__(self, kind: str = "blitz", device: str = "auto"):  # auto: CUDA, then MPS, then CPU
        self.model = m2model.from_pretrained(type=kind, device=device, save_root=str(MODEL_DIR))
        self.model.eval()
        self.device = next(self.model.parameters()).device
        all_moves = get_all_possible_moves()
        self.move_to_idx = {m: i for i, m in enumerate(all_moves)}
        self.elo_dict = create_elo_dict()

    @staticmethod
    def encode(board: chess.Board) -> np.ndarray:
        """Same as maia2.utils.board_to_tensor(board, mirrored for Black), from bitboards."""
        b = board.mirror() if board.turn == chess.BLACK else board
        t = np.zeros((18, 64), dtype=np.float32)
        for color, off in ((chess.WHITE, 0), (chess.BLACK, 6)):
            for pt in range(1, 7):
                sq = list(chess.SquareSet(b.pieces_mask(pt, color)))
                if sq:
                    t[pt - 1 + off, sq] = 1.0
        if b.turn == chess.WHITE:
            t[12, :] = 1.0
        rights = (b.has_kingside_castling_rights(chess.WHITE), b.has_queenside_castling_rights(chess.WHITE),
                  b.has_kingside_castling_rights(chess.BLACK), b.has_queenside_castling_rights(chess.BLACK))
        for i, r in enumerate(rights):
            if r:
                t[13 + i, :] = 1.0
        # Maia-2 was trained on boards rebuilt from FEN, where the en passant square only
        # appears when an en passant capture is legal (python-chess keeps it after any
        # double push). Match the FEN convention.
        if b.ep_square is not None and b.has_legal_en_passant():
            t[17, b.ep_square] = 1.0
        return t.reshape(18, 8, 8)

    def legal(self, board: chess.Board) -> tuple[list[chess.Move], list[int]]:
        black = board.turn == chess.BLACK
        moves, idxs = [], []
        for mv in board.legal_moves:
            u = mv.uci()
            i = self.move_to_idx.get(mirror_move(u) if black else u)
            if i is not None:
                moves.append(mv)
                idxs.append(i)
        return moves, idxs

    @torch.no_grad()
    def policy(self, boards: list[chess.Board], self_elos: list[int], oppo_elos: list[int]):
        """Full legal-move distributions: list of (moves, probs) per board."""
        x = torch.from_numpy(np.stack([self.encode(b) for b in boards])).to(self.device)
        se = torch.tensor([map_to_category(e, self.elo_dict) for e in self_elos], device=self.device)
        oe = torch.tensor([map_to_category(e, self.elo_dict) for e in oppo_elos], device=self.device)
        logits, _, _ = self.model(x, se, oe)
        logits = logits.float().cpu().numpy()
        out = []
        for i, b in enumerate(boards):
            moves, idxs = self.legal(b)
            z = logits[i, idxs].astype(np.float64)
            p = np.exp(z - z.max())
            out.append((moves, p / p.sum()))
        return out


def finished(b: chess.Board) -> str | None:
    """Game-ending conditions checked during play-outs (no clocks, so no time losses)."""
    if b.is_checkmate():
        return "checkmate"
    if b.is_stalemate() or b.is_insufficient_material():
        return "draw"
    if b.halfmove_clock >= 100 or b.is_repetition(3):
        return "draw"
    return None


def play_out(maia2: Maia2, starts: list[chess.Board], white_elos: list[int], black_elos: list[int],
             rng: np.random.Generator, max_plies: int = 160, temperature: float = 1.0,
             batch_size: int = 2048):
    """Play every start position to the end, both sides sampled from Maia-2.

    Returns, per game: (result for White in {1, 0.5, 0} or None if unfinished, plies, final board).
    Unfinished games (ply cap) are returned with result None for the caller to adjudicate.
    """
    boards = [b.copy(stack=False) for b in starts]
    n = len(boards)
    result: list[float | None] = [None] * n
    plies = [0] * n
    active = []
    for i, b in enumerate(boards):
        f = finished(b)
        if f:
            result[i] = _score(b, f)
        else:
            active.append(i)
    step = 0
    while active and step < max_plies:
        nxt = []
        for s in range(0, len(active), batch_size):
            chunk = active[s:s + batch_size]
            bs = [boards[i] for i in chunk]
            se = [white_elos[i] if boards[i].turn == chess.WHITE else black_elos[i] for i in chunk]
            oe = [black_elos[i] if boards[i].turn == chess.WHITE else white_elos[i] for i in chunk]
            for i, (moves, p) in zip(chunk, maia2.policy(bs, se, oe)):
                if temperature != 1.0:
                    p = p ** (1 / temperature)
                    p = p / p.sum()
                mv = moves[rng.choice(len(moves), p=p)]
                boards[i].push(mv)
                plies[i] += 1
                f = finished(boards[i])
                if f:
                    result[i] = _score(boards[i], f)
                else:
                    nxt.append(i)
        active = nxt
        step += 1
    return [(result[i], plies[i], boards[i]) for i in range(n)]


def _score(b: chess.Board, how: str) -> float:
    if how == "checkmate":
        return 0.0 if b.turn == chess.WHITE else 1.0
    return 0.5
