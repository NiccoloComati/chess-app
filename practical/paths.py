"""Local layout. Large files live outside the repo (which sits in OneDrive).

Override the root with the CHESS_LOCAL environment variable.
"""
import os
from pathlib import Path

LOCAL = Path(os.environ.get("CHESS_LOCAL", Path.home() / "chess-local"))
BIN = LOCAL / "bin"
DATA = LOCAL / "data"
THIRD_PARTY = LOCAL / "third_party"

STOCKFISH = BIN / ("stockfish.exe" if os.name == "nt" else "stockfish")
