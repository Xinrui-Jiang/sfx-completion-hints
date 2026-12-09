"""Shared code of the baseline drivers. It needs only numpy and soundfile.

Every driver edits one window at a time. Its input is the base sound of the window and the one-sentence description
of the sequence, both written by prep_inputs.py. Its output is one file <id>__w<i>.wav per window at 44.1 kHz mono,
cut or zero-padded to the window length, so that evaluate.py can score it.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
HERE = Path(__file__).resolve().parent
HEADER = "TrackType: SFX. Game ability sound effects. "
# the folder that holds the code of the editors, one subfolder per editor
BASELINES_DIR = os.environ.get("BASELINES_DIR", ".")


def add_arguments(parser):
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--split", default="test")
    parser.add_argument("--shard", default="0/1", help="i/n takes every n-th window starting at window i, to spread a run over several GPUs")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many windows")


def load_windows(a):
    """Read the windows of the split. Windows that already have an output file are skipped, so a run can be resumed."""
    rows = [json.loads(line) for line in open(HERE / "work" / a.split / "inputs.jsonl", encoding="utf-8")]
    rows = [r for r in rows if not r["empty"]]
    i, n = (int(x) for x in a.shard.split("/"))
    rows = [r for j, r in enumerate(rows) if j % n == i]
    todo = [r for r in rows if not (Path(a.out) / f"{r['id']}__w{r['w']}.wav").exists()]
    print(f"{a.split}, shard {a.shard}: {len(rows)} windows, {len(rows) - len(todo)} already done", flush=True)
    return todo[:a.limit] if a.limit else todo


def read_wav(path):
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y.mean(1), sr


def to_mono(y, sr):
    """Mix to mono and resample to 44.1 kHz."""
    y = np.asarray(y, dtype="float32")
    if y.ndim == 2:
        y = y.mean(1) if y.shape[0] > y.shape[1] else y.mean(0)
    y = y.reshape(-1)
    if sr != SR and len(y) > 1:
        n = int(round(len(y) * SR / sr))
        y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype("float32")
    return y


def save_output(out_dir, row, y, sr):
    """Write the output of one window. The level is scaled down only when the peak exceeds 1."""
    y = to_mono(y, sr)
    n = row["n"]
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1.0:
        y = y / peak
    path = Path(out_dir) / f"{row['id']}__w{row['w']}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), y.astype("float32"), SR)
    os.replace(tmp, path)


class Timer:
    """Prints the time of every window and a summary at the end."""

    def __init__(self, name):
        self.name, self.seconds = name, []

    def add(self, row, start):
        self.seconds.append(time.time() - start)
        print(f"[{self.name}] {row['id']}__w{row['w']} {self.seconds[-1]:.2f} s", flush=True)

    def summary(self):
        s = self.seconds
        print(f"[{self.name}] {len(s)} windows, mean {np.mean(s) if s else 0:.2f} s, total {np.sum(s) if s else 0:.0f} s", flush=True)
