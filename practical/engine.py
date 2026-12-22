"""Stockfish via python-chess (Stockfish is GPL-3.0; run as a separate process)."""
from __future__ import annotations

import chess
import chess.engine

from .paths import STOCKFISH


def open_stockfish(threads: int = 8, hash_mb: int = 512) -> chess.engine.SimpleEngine:
    eng = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    eng.configure({"Threads": threads, "Hash": hash_mb})
    return eng


def candidates(eng: chess.engine.SimpleEngine, board: chess.Board, multipv: int = 10,
               depth: int = 16, time_limit: float | None = None) -> list[tuple[chess.Move, int]]:
    """Top moves with centipawn scores from the side to move's view (mate mapped to +-10000).

    Stops at `depth` or after `time_limit` seconds, whichever comes first.
    """
    infos = eng.analyse(board, chess.engine.Limit(depth=depth, time=time_limit), multipv=multipv)
    res = []
    for info in infos:
        if "pv" not in info:
            continue
        cp = info["score"].pov(board.turn).score(mate_score=10000)
        res.append((info["pv"][0], cp))
    return res
