# Practical move explorer

Stockfish finds the objectively best move. This tool asks a different question:
**which move scores best in practice against a human of a given rating?** It combines
Stockfish with Maia-3, a model trained to predict the moves real Lichess players make.
It then weighs each candidate move by how a player of your opponent's rating is likely
to reply, and how games tend to go from there.

For preparation and post-game analysis only. Using it during a game breaks fair-play rules.

## Setup

You need **Python 3.10–3.13** and **git**. Works on Windows, Linux and Apple Silicon Macs
(M1 or later, macOS 14 Sonoma or later; Intel Macs are not supported). An NVIDIA GPU is optional; everything runs on
a normal CPU, just more slowly.

- **Windows:** Python from [python.org](https://www.python.org/downloads/) (tick "Add python.exe to PATH"), git from [git-scm.com](https://git-scm.com).
- **Mac:** the Python that comes with macOS is too old. Install one with `brew install python@3.12`, or from [python.org](https://www.python.org/downloads/). Git comes with `xcode-select --install`.

```sh
git clone https://github.com/NiccoloComati/chess-app.git
cd chess-app
python scripts/setup_env.py      # Windows
python3 scripts/setup_env.py     # Mac / Linux
```

The script takes 5–15 minutes and downloads about 1–3 GB (PyTorch, Stockfish 19,
model weights). Large files go in `~/chess-local` and the Python environment in
`~/venvs/chess-app`, both outside the repo. Re-running it is safe.

## Run

```sh
# Windows (PowerShell)
~\venvs\chess-app\Scripts\python.exe demo\server.py
# macOS / Linux
~/venvs/chess-app/bin/python demo/server.py
```

Then open http://127.0.0.1:8765. Make moves on the board, or paste a PGN (ratings are read
from its headers), and press **Analyse**. The page shows each step:

0. **Human instinct**: what a player of your rating would usually play.
1. **Engine candidates**: Stockfish's best moves, within a margin of the best (50 centipawns by default).
2. **Opponent replies**: how a player of your opponent's rating is likely to answer each one.
3. **Outcomes**: your expected score after each reply, from human games.
4. **Ranking**: the candidate with the best expected score is the practical pick.

Hover over any move to see the position and the likely replies on the board.

The **Evaluation** page (http://127.0.0.1:8765/eval) shows results of testing the
pick against Stockfish's top move. To produce your own, see `scripts/eval_pick_vs_sf.py`
(run setup with `--with-sample` first to fetch the games it uses).

## Caveats

- It looks only one reply ahead, and the human models ignore the clock.
- Differences between candidate moves are often small, a few points per 100 games.
- Results can vary slightly between runs, because Stockfish on several threads is not deterministic.

## Credits and licenses

- [Maia-3](https://github.com/CSSLab/maia3) (AGPL-3.0) and [Maia-2](https://github.com/CSSLab/maia2) (MIT), CSSLab, University of Toronto
- [Stockfish](https://stockfishchess.org) (GPL-3.0)
- Game data: [Lichess database](https://database.lichess.org) (CC0)
- Piece images: cburnett set by Colin M.L. Burnett (GPLv2+), see `demo/static/pieces/LICENSE.md`
