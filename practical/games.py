"""Read sampled Lichess games into per-position records."""
from __future__ import annotations

import chess
import chess.pgn

RESULT_WHITE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def load_positions(pgn_path, min_ply: int = 20):
    """One record per position from ply `min_ply` on (Maia test sets drop the first 10 moves).

    Each record: game index, ply, board (with move stack), played move, ratings of the side
    to move and its opponent, that side's clock before the move, and the game result from
    that side's view. Returns (records, number of games read).
    """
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
