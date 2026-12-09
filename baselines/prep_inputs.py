"""Prepare the inputs of the baseline editors.

Usage:
    python prep_inputs.py --windows ../sfxfill/gen/test_k2 --split test

The folder given by --windows holds the window lists <id>.json that infer.py writes. For every window to generate,
the script writes the base sound of the window to work/<split>/in/<id>__w<i>.wav, cut or zero-padded to the window
length. It also writes work/<split>/inputs.jsonl with one line per window, which holds the file name, the window
length and the one-sentence description of the sequence.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sfxfill"))
from data import DATASET_DIR, SR, Captions, Sequence  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--windows", required=True, help="folder with the <id>.json window lists written by infer.py")
p.add_argument("--split", default="test")
p.add_argument("--captions", default=None, help="captions file, by default captions.jsonl in the dataset folder")
a = p.parse_args()

manifest = {}
for line in open(DATASET_DIR / "manifest_ability.jsonl"):
    rec = json.loads(line)
    manifest[rec["id"]] = rec
captions = Captions(a.captions)
in_dir = HERE / "work" / a.split / "in"
in_dir.mkdir(parents=True, exist_ok=True)
rows = []
lists = sorted(Path(a.windows).glob("*.json"))
if not lists:
    raise SystemExit(f"no window lists <id>.json in {a.windows}")
for jf in lists:
    rec = json.load(open(jf))
    sid = rec["id"]
    if manifest[sid]["split"] != a.split:
        raise SystemExit(f"{sid} belongs to the split {manifest[sid]['split']}")
    seq = Sequence(manifest[sid])
    for w in rec["windows"]:
        if w["known"]:
            continue
        i = w["index"]
        n = int(round(float(w["window_len_s"]) * SR))
        base = seq.base_audio(i)
        if base is None:
            base = np.zeros(n, "float32")
        base = base[:n] if len(base) >= n else np.pad(base, (0, n - len(base)))
        path = in_dir / f"{sid}__w{i}.wav"
        sf.write(str(path), base, SR, subtype="PCM_16")
        rows.append(dict(id=sid, w=i, len_s=float(w["window_len_s"]), n=n, in_wav=str(path), prompt=captions.lines.get(sid, ""), empty=bool(w["empty"])))
with open(HERE / "work" / a.split / "inputs.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{a.split}: {len(set(r['id'] for r in rows))} sequences, {sum(not r['empty'] for r in rows)} windows to edit")
