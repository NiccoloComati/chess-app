"""One-command setup for this project on Windows, macOS or Linux.

Needs Python 3.10-3.13 and git on PATH, and an internet connection. Run from the repo root:

    python scripts/setup_env.py        (Windows)
    python3 scripts/setup_env.py       (macOS, Linux)

Supported: Windows and Linux (x86-64 or ARM), and Apple Silicon Macs on macOS 14 or later. Not Intel Macs.

It creates a virtual environment, installs PyTorch (CUDA build if an NVIDIA GPU is
found, otherwise CPU; Apple Silicon uses the standard build), installs the Python
packages, clones Maia-3 and Maia-2 at tested commits, downloads Stockfish 19 and the
model weights, then checks that everything runs. Re-running it is safe: finished
steps are skipped.

Large files go outside the repo, in ~/chess-local (set CHESS_LOCAL to change it).
Options: --venv PATH, --cpu (force the CPU build of PyTorch), --with-sample
(also stream 3,000 Lichess blitz games for the probe and evaluation scripts).
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOCAL = Path(os.environ.get("CHESS_LOCAL", Path.home() / "chess-local"))
TORCH_VERSION = "2.14.1"
MAIA = {  # tested commits
    "maia3": ("https://github.com/CSSLab/maia3.git", "1e13597c42d4858b7cfd7cfdae01e297263364b2"),
    "maia2": ("https://github.com/CSSLab/maia2.git", "f2a55e6d616907c092aad73cde7db9fbcb863515"),
}
SF_RELEASE = "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"


def step(msg: str):
    print(f"\n==> {msg}", flush=True)


def run(cmd: list, **kw):
    print("   $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def has_nvidia() -> bool:
    if platform.system() == "Darwin" or not shutil.which("nvidia-smi"):
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


def stockfish_asset() -> tuple[str, str]:
    system, machine = platform.system(), platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if system == "Windows":
        return ("stockfish-windows-arm64-universal.zip" if arm else "stockfish-windows-x86-64-universal.zip"), "stockfish.exe"
    if system == "Darwin":
        return "stockfish-macos-universal.tar.gz", "stockfish"
    if system == "Linux":
        return ("stockfish-linux-arm64-universal.tar.gz" if arm else "stockfish-linux-x86-64-universal.tar.gz"), "stockfish"
    sys.exit(f"No Stockfish build configured for {system} {machine}")


def download(url: str, dest: Path):
    """curl when available (macOS, Linux, Windows 10+): it uses the system's certificates, which
    python.org builds of Python on macOS lack until "Install Certificates.command" has been run."""
    if shutil.which("curl"):
        run(["curl", "-fsSL", "-o", dest, url])
    else:
        urllib.request.urlretrieve(url, dest)


def install_stockfish():
    asset, exe_name = stockfish_asset()
    dest = LOCAL / "bin" / exe_name
    if dest.exists():
        print(f"   already installed: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / asset
        print(f"   downloading {asset} (~80 MB)", flush=True)
        download(SF_RELEASE + asset, archive)
        out = Path(tmp) / "x"
        if asset.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
        else:
            with tarfile.open(archive) as t:
                t.extractall(out, filter="data") if sys.version_info >= (3, 12) else t.extractall(out)
        # the binary is the largest file whose name starts with "stockfish" (not .sh/.txt/.md)
        bins = [p for p in out.rglob("stockfish*") if p.is_file() and p.suffix in ("", ".exe")]
        if not bins:
            sys.exit("Could not find the Stockfish binary in the archive")
        src = max(bins, key=lambda p: p.stat().st_size)
        shutil.copy2(src, dest)
        lic = next(out.rglob("Copying.txt"), None)
        if lic:
            shutil.copy2(lic, dest.parent / "STOCKFISH-LICENSE.txt")
    if os.name != "nt":
        dest.chmod(0o755)
    print(f"   installed {dest}")


def clone(name: str):
    url, commit = MAIA[name]
    path = LOCAL / "third_party" / name
    if not (path / ".git").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--quiet", url, path])
    run(["git", "-C", path, "fetch", "--quiet", "origin"])
    run(["git", "-C", path, "checkout", "--quiet", commit])
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--venv", default=str(Path.home() / "venvs" / "chess-app"))
    ap.add_argument("--cpu", action="store_true", help="install the CPU build of PyTorch even if a GPU is present")
    ap.add_argument("--with-sample", action="store_true", help="also stream 3,000 Lichess blitz games (~1 min)")
    args = ap.parse_args()

    if not ((3, 10) <= sys.version_info[:2] <= (3, 13)):
        sys.exit(f"Python 3.10-3.13 is required; this is {platform.python_version()}")
    if not shutil.which("git"):
        hint = "run: xcode-select --install" if platform.system() == "Darwin" else "install it from https://git-scm.com"
        sys.exit(f"git is required: {hint}, then re-run")
    if platform.system() == "Darwin" and platform.machine() == "x86_64":
        sys.exit("Intel Macs are not supported: PyTorch stopped publishing builds for them after 2.2, "
                 "which is too old for this project's packages. Apple Silicon Macs (M1 or later) work.")
    if platform.system() == "Darwin" and int((platform.mac_ver()[0] or "0").split(".")[0]) < 14:
        sys.exit(f"macOS 14 (Sonoma) or later is required (PyTorch {TORCH_VERSION} builds); this is macOS {platform.mac_ver()[0]}")
    venv = Path(args.venv).expanduser()
    print(f"Repo:          {REPO}\nLarge files:   {LOCAL}\nVirtual env:   {venv}")

    step("Python virtual environment")
    py = venv_python(venv)
    if not py.exists():
        run([sys.executable, "-m", "venv", venv])
    run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])

    step("PyTorch")
    gpu = has_nvidia() and not args.cpu
    if platform.system() == "Darwin":
        index, label = None, "standard build (Apple Silicon GPU via MPS)"
    elif gpu:
        index, label = "https://download.pytorch.org/whl/cu130", "CUDA 13.0 build (NVIDIA GPU found)"
    else:
        index, label = "https://download.pytorch.org/whl/cpu", "CPU build (no NVIDIA GPU found)"
    print(f"   {label}")
    cmd = [py, "-m", "pip", "install", "--quiet", f"torch=={TORCH_VERSION}"] + (["--index-url", index] if index else [])
    try:
        run(cmd)
    except subprocess.CalledProcessError:
        print(f"   torch {TORCH_VERSION} not available here; installing the latest compatible version")
        run([c for c in cmd if not str(c).startswith("torch==")] + ["torch"])

    step("Python packages")
    run([py, "-m", "pip", "install", "--quiet", "-r", REPO / "requirements.txt"])

    step("Maia-3 and Maia-2 (human-move models)")
    run([py, "-m", "pip", "install", "--quiet", "-e", clone("maia3")])
    run([py, "-m", "pip", "install", "--quiet", "--no-deps", "-e", clone("maia2")])

    step("Stockfish 19")
    install_stockfish()

    step("Model weights (Maia-3 5M from Hugging Face, Maia-2 blitz from Google Drive)")
    env = {**os.environ, "CHESS_LOCAL": str(LOCAL)}
    if platform.system() == "Darwin":  # give urllib in the venv a certificate bundle (certifi comes with requests)
        ca = subprocess.run([str(py), "-c", "import certifi; print(certifi.where())"], capture_output=True, text=True)
        if ca.returncode == 0:
            env["SSL_CERT_FILE"] = ca.stdout.strip()
    run([py, "-c", "from maia3.model_registry import resolve_model_spec, resolve_checkpoint_path; "
                   "print('   maia3-5m:', resolve_checkpoint_path(resolve_model_spec('maia3-5m')))"], cwd=REPO, env=env)
    run([py, "-c", "from practical.maia2_sim import Maia2; m = Maia2(); print('   maia2 blitz on', m.device)"],
        cwd=REPO, env=env)

    if args.with_sample:
        step("Sample of Lichess blitz games")
        run([py, "scripts/sample_lichess.py", "--month", "2026-11", "--games", "3000"], cwd=REPO, env=env)

    step("Check: rank one position end to end")
    check = (
        "import chess, time\n"
        "from practical.maia import Maia3\n"
        "from practical.engine import open_stockfish\n"
        "from practical.ranker import Settings, rank\n"
        "b = chess.Board()\n"
        "for u in 'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6'.split(): b.push_uci(u)\n"
        "m = Maia3('maia3-5m'); e = open_stockfish()\n"
        "t = time.perf_counter(); r = rank(b, m, e, Settings(depth=12, time_cap=2.0, leaf_engine=False)); e.quit()\n"
        "print(f'   Stockfish #1 {r[\"sf_pick\"].san}, practical pick {r[\"pick\"].san} '\n"
        "      f'({time.perf_counter() - t:.1f}s, Maia-3 on {m.device})')\n"
    )
    run([py, "-c", check], cwd=REPO, env=env)

    print(f"""
Setup complete.

Start the demo:
    {py} demo/server.py
then open http://127.0.0.1:8765 (Explorer) or http://127.0.0.1:8765/eval (Evaluation).
""" + ("" if os.environ.get("CHESS_LOCAL") or LOCAL == Path.home() / "chess-local" else
       f"Set CHESS_LOCAL={LOCAL} before running the demo or scripts.\n"))


if __name__ == "__main__":
    main()
