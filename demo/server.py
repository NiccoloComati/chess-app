"""Local demo: shows each layer of the practical-move ranker for any position.

Run:
  python demo/server.py [--port 8765] [--model maia3-5m]
then open http://127.0.0.1:8765

Binds to 127.0.0.1 only. For preparation and post-game analysis, not live play.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from practical.engine import open_stockfish  # noqa: E402
from practical.maia import Maia3  # noqa: E402
from practical.ranker import Settings, engine_score, rank  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MODELS = ["maia3-5m", "maia3-23m", "maia3-79m"]
LOCK = threading.Lock()
STATE: dict = {"maia": {}, "engine": None}


def get_maia(name: str) -> Maia3:
    if name not in MODELS:
        raise ValueError(f"unknown model {name}")
    if name not in STATE["maia"]:
        print(f"loading {name} ...", flush=True)
        STATE["maia"][name] = Maia3(name)
    return STATE["maia"][name]


def get_engine():
    eng = STATE["engine"]
    if eng is None:
        eng = STATE["engine"] = open_stockfish(threads=8, hash_mb=512)
    return eng


def build_board(fen: str | None, moves: list[str]) -> chess.Board:
    board = chess.Board(fen) if fen else chess.Board()
    for u in moves:
        m = chess.Move.from_uci(u)
        if m not in board.legal_moves:
            raise ValueError(f"illegal move {u} in {board.fen()}")
        board.push(m)
    return board


def position_info(fen: str | None, moves: list[str]) -> dict:
    board = build_board(fen, moves)
    replay = chess.Board(fen) if fen else chess.Board()
    sans = []
    for m in board.move_stack:
        sans.append(replay.san(m))
        replay.push(m)
    legal = [{"uci": m.uci(), "san": board.san(m), "from": chess.square_name(m.from_square),
              "to": chess.square_name(m.to_square)} for m in board.legal_moves]
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "legal": legal,
        "history_san": sans,
        "start_fen": fen or chess.STARTING_FEN,
        "last_move": board.move_stack[-1].uci() if board.move_stack else None,
        "check": board.is_check(),
        "game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else None,
    }


def import_pgn(text: str) -> dict:
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None:
        raise ValueError("could not parse PGN")
    h = game.headers
    fen = h.get("FEN") if h.get("SetUp") == "1" or "FEN" in h else None
    moves = [m.uci() for m in game.mainline_moves()]
    if not moves and fen is None:
        raise ValueError("PGN has no moves")

    def elo(k):
        try:
            return int(h.get(k, ""))
        except ValueError:
            return None
    return {"fen": fen, "moves": moves, "white": h.get("White"), "black": h.get("Black"),
            "white_elo": elo("WhiteElo"), "black_elo": elo("BlackElo")}


def analyze(req: dict) -> dict:
    board = build_board(req.get("fen"), req.get("moves", []))
    if board.is_game_over():
        raise ValueError("game is over in this position")
    s = Settings(
        self_elo=int(req.get("self_elo", 1500)), oppo_elo=int(req.get("oppo_elo", 1500)),
        multipv=max(2, min(12, int(req.get("multipv", 8)))),
        depth=max(8, min(24, int(req.get("depth", 16)))),
        time_cap=max(0.5, min(15.0, float(req.get("time_cap", 3.0)))),
        margin=max(0, min(500, int(req.get("margin", 50)))),
        mass=max(0.5, min(0.995, float(req.get("mass", 0.95)))),
        leaf_engine=bool(req.get("leaf_engine", True)),
        leaf_depth=max(6, min(16, int(req.get("leaf_depth", 10)))),
    )
    with LOCK:
        maia = get_maia(req.get("model", "maia3-5m"))
        eng = get_engine()
        t = time.perf_counter()
        root = maia.predict([board], s.self_elo, s.oppo_elo)[0]
        t_root = time.perf_counter() - t
        res = rank(board, maia, eng, s)
    res["timings"]["maia_root"] = t_root

    you = "white" if board.turn == chess.WHITE else "black"
    instinct = [{"uci": m.uci(), "san": board.san(m), "p": p}
                for m, p in zip(root.moves[:10], root.probs[:10])]
    cands = []
    for c in res["candidates"]:
        cands.append({
            "uci": c.move.uci(), "san": c.san, "cp": c.cp, "sf_rank": c.sf_rank,
            "engine_score": engine_score(c.cp),
            "eligible": c.eligible, "fen_after": c.fen_after, "terminal": c.terminal,
            "coverage": c.coverage, "value": c.value, "engine_value": c.engine_value,
            "replies": [{
                "uci": r.move.uci(), "san": r.san, "p": r.prob, "raw_p": r.raw_prob,
                "wdl": r.wdl, "score": r.score, "engine_cp": r.engine_cp,
                "engine_score": r.engine_score, "terminal": r.terminal,
            } for r in c.replies],
        })
    sans_cands = {c["uci"]: c for c in cands}
    for row in instinct:
        c = sans_cands.get(row["uci"])
        row["cp"] = c["cp"] if c else None
    return {
        "you": you,
        "settings": s.__dict__,
        "root_wdl": root.wdl,
        "root_score": root.wdl[0] + 0.5 * root.wdl[1],
        "instinct": instinct,
        "candidates": cands,
        "pick": res["pick"].move.uci() if res.get("pick") else None,
        "sf_pick": res["sf_pick"].move.uci() if res.get("sf_pick") else None,
        "timings": res["timings"],
    }


def eval_results(query: str) -> dict:
    """Evaluation runs written by scripts/eval_pick_vs_sf.py (data/eval/<run>/summary.json)."""
    from urllib.parse import parse_qs

    from practical.paths import DATA
    root = DATA / "eval"
    runs = sorted(p.name for p in root.glob("*") if (p / "summary.json").exists()) if root.exists() else []
    name = parse_qs(query).get("run", [None])[0]
    if name is None and runs:
        name = max(runs, key=lambda r: (root / r / "summary.json").stat().st_mtime)
    if name not in runs:
        return {"runs": runs, "summary": None}
    return {"runs": runs, "run": name,
            "summary": json.loads((root / name / "summary.json").read_text(encoding="utf-8"))}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/api/eval":
            return self._json(200, eval_results(query))
        if path == "/":
            path = "/index.html"
        elif path == "/eval":
            path = "/eval.html"
        f = (STATIC / path.lstrip("/")).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8",
                 ".svg": "image/svg+xml"}.get(f.suffix, "application/octet-stream")
        self._send(200, f.read_bytes(), ctype)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/position":
                return self._json(200, position_info(req.get("fen"), req.get("moves", [])))
            if self.path == "/api/import":
                return self._json(200, import_pgn(req.get("pgn", "")))
            if self.path == "/api/analyze":
                return self._json(200, analyze(req))
            if self.path == "/api/meta":
                return self._json(200, {"models": MODELS, "loaded": list(STATE["maia"])})
            return self._json(404, {"error": "unknown endpoint"})
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except Exception as e:  # keep the server alive; show the error in the page
            traceback.print_exc()
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="maia3-5m", choices=MODELS)
    args = ap.parse_args()
    get_maia(args.model)
    get_engine()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"demo ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        if STATE["engine"] is not None:
            STATE["engine"].quit()


if __name__ == "__main__":
    main()
