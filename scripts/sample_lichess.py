"""Stream a Lichess monthly dump and keep a small sample of rated blitz games.

The dump is read over HTTP and decompressed on the fly, so the full ~30 GB file
is never stored. Reading stops once enough games are kept, so the sample comes
from the start of the month (a time-of-day bias that is acceptable for phase 1).

Filters: "Rated Blitz game", both ratings present, clock comments present,
Termination == Normal or Time forfeit, at least 20 plies.

Usage:
  python scripts/sample_lichess.py --month 2026-11 --games 3000
"""
import argparse
import io
import sys
import urllib.request
from pathlib import Path

import chess.pgn
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practical.paths import DATA  # noqa: E402

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def iter_raw_games(text_stream):
    """Yield raw PGN text per game (headers + movetext)."""
    buf = []
    seen_moves = False
    for line in text_stream:
        if line.startswith("[Event ") and seen_moves:
            yield "".join(buf)
            buf, seen_moves = [], False
        buf.append(line)
        if line.strip() and not line.startswith("["):
            seen_moves = True
    if buf:
        yield "".join(buf)


def keep(raw: str) -> bool:
    if '[Event "Rated Blitz game"]' not in raw:
        return False
    if "%clk" not in raw:
        return False
    if '[WhiteElo "?"]' in raw or '[BlackElo "?"]' in raw:
        return False
    if not ('[Termination "Normal"]' in raw or '[Termination "Time forfeit"]' in raw):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2026-11")
    ap.add_argument("--games", type=int, default=3000)
    args = ap.parse_args()

    out_dir = DATA / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"blitz_{args.month}_sample.pgn"

    req = urllib.request.Request(URL.format(month=args.month),
                                 headers={"User-Agent": "chess-research-sampler"})
    kept = scanned = 0
    with urllib.request.urlopen(req) as resp, open(out_path, "w", encoding="utf-8") as out:
        reader = zstandard.ZstdDecompressor().stream_reader(resp)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        for raw in iter_raw_games(text):
            scanned += 1
            if not keep(raw):
                continue
            game = chess.pgn.read_game(io.StringIO(raw))
            if game is None or game.errors or game.end().ply() < 20:
                continue
            out.write(raw.rstrip() + "\n\n")
            kept += 1
            if kept >= args.games:
                break
    print(f"scanned {scanned} games, kept {kept} -> {out_path}")


if __name__ == "__main__":
    main()
