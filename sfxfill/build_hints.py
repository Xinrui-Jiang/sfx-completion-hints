"""Compute the transformation hints for every sequence.

For each window that holds a sound on both skins, the script embeds the two sounds with BEATs and takes the cosine
distance d between the embeddings. The hint h of the window is the share of such training windows whose distance is
at most d, so h is a percentile between 0 and 1. A window whose sound is the same on both skins gets h = 0. A window
with a sound on only one of the two skins gets h = 1.

Usage:
    python build_hints.py --beats_dir <folder with BEATs.py> --beats_ckpt <BEATs_iter3_plus_AS2M.pt> \
        --out hints.json --three_level_out hints_q3.json

BEATs.py and the checkpoint come from https://github.com/microsoft/unilm/tree/master/beats .
"""
import argparse
import json
import sys

import librosa
import numpy as np
import torch

from data import SR, load_sequences

CLIP_S = 5.0  # every sound is cut or padded to this length before embedding


def load_beats(code_dir, checkpoint, device):
    sys.path.insert(0, code_dir)
    from BEATs import BEATs, BEATsConfig
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = BEATs(BEATsConfig(state["cfg"]))
    model.load_state_dict(state["model"], strict=False)
    return model.eval().to(device)


def prepare(y):
    """Scale to peak 1, cut or pad to 5 s and resample to 16 kHz."""
    y = np.asarray(y, dtype="float32")
    peak = float(np.abs(y).max())
    if peak > 1e-8:
        y = y / peak
    n = int(CLIP_S * SR)
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return librosa.resample(y, orig_sr=SR, target_sr=16000, res_type="soxr_hq").astype("float32")


@torch.no_grad()
def embed(model, sounds, device, batch_size=32):
    """Return one unit-length embedding per sound."""
    out = []
    for i in range(0, len(sounds), batch_size):
        x = torch.from_numpy(np.stack([prepare(y) for y in sounds[i:i + batch_size]])).to(device)
        features, _ = model.extract_features(x)
        out.append(torch.nn.functional.normalize(features.mean(1).float(), dim=-1).cpu().numpy().astype("float64"))
    return np.concatenate(out)


def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    beats = load_beats(a.beats_dir, a.beats_ckpt, device)

    # one record per window, with the kind of the window and the two sounds of a paired window
    sequences, paths, sounds = [], {}, []
    for split in ("train", "val", "test"):
        for seq in load_sequences(split, a.max_seq_s):
            windows = []
            for i, w in enumerate(seq.windows):
                base = w["_base"]
                base_file = seq.base_dir / base["slot_wav"] if base is not None and str(base.get("is_empty")).lower() != "true" and base.get("slot_wav") not in (None, "None") else None
                skin_file = seq.dir / w["slot_wav"] if not w["_empty"] and w.get("slot_wav") not in (None, "None") else None
                base_file = base_file if base_file is not None and base_file.exists() else None
                skin_file = skin_file if skin_file is not None and skin_file.exists() else None
                base_sounds = base is not None and str(base.get("is_empty")).lower() != "true"
                if w["_empty"]:
                    kind = "skin_empty" if base_sounds else "both_empty"
                elif skin_file is not None and base_file is not None:
                    kind = "paired"
                else:
                    kind = "nobase"
                rec = dict(idx=i, kind=kind, same=bool(w.get("same_as_base")), files=None)
                if kind == "paired":
                    for f, audio in ((skin_file, seq.skin_audio(i)), (base_file, seq.base_audio(i))):
                        if str(f) not in paths:
                            paths[str(f)] = len(sounds)
                            sounds.append(audio)
                    rec["files"] = (paths[str(skin_file)], paths[str(base_file)])
                windows.append(rec)
            sequences.append(dict(id=seq.id, split=split, windows=windows))
    print(f"{len(sequences)} sequences, {len(sounds)} sounds to embed", flush=True)
    emb = embed(beats, sounds, device)

    for s in sequences:
        for w in s["windows"]:
            w["d"] = None
            if w["kind"] == "paired":
                d = max(0.0, float(1.0 - emb[w["files"][0]] @ emb[w["files"][1]]))
                w["d"] = 0.0 if ((w["same"] or d < 1e-6) and d < 1e-4) else d
    train_d = np.sort(np.array([w["d"] for s in sequences if s["split"] == "train" for w in s["windows"] if w["kind"] == "paired"]))

    def hint(w):
        if w["kind"] == "paired":
            return 0.0 if (w["same"] or w["d"] < 1e-6) else float(np.searchsorted(train_d, w["d"], side="right") / len(train_d))
        return 0.0 if w["kind"] == "both_empty" else 1.0

    out = {}
    for s in sequences:
        out[s["id"]] = [dict(idx=w["idx"], h=round(hint(w), 4), d=None if w["d"] is None else round(w["d"], 5), kind=w["kind"], same=w["same"]) for w in s["windows"]]
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    meta = dict(emb="BEATs iter3+ AS2M, 5 s, peak-normalised", n_train_paired=int(len(train_d)),
                train_d_quantiles={str(q): float(np.quantile(train_d, q)) for q in quantiles},
                rule="h = fraction of audible paired training windows whose distance d is <= this window's d; identical to base or d=0 -> 0; "
                     "no base counterpart -> 1; new skin empty and base audible -> 1; both empty -> 0")
    json.dump(dict(meta=meta, seqs=out), open(a.out, "w"), ensure_ascii=False)
    print(f"wrote {a.out} with {len(out)} sequences", flush=True)

    if a.three_level_out:
        def level(h):
            return 0.0 if h < 1 / 3 else (0.5 if h < 2 / 3 else 1.0)
        coarse = {k: [dict(w, h=level(w["h"])) for w in v] for k, v in out.items()}
        note = "three-level version: h<1/3 -> 0, 1/3<=h<2/3 -> 0.5, h>=2/3 -> 1"
        json.dump(dict(meta=dict(meta, note=note), seqs=coarse), open(a.three_level_out, "w"), ensure_ascii=False)
        print(f"wrote {a.three_level_out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beats_dir", required=True, help="folder that holds BEATs.py")
    p.add_argument("--beats_ckpt", required=True, help="BEATs checkpoint file")
    p.add_argument("--out", default="hints.json")
    p.add_argument("--three_level_out", default=None, help="also write the hints rounded to three levels")
    p.add_argument("--max_seq_s", type=float, default=24.0, help="longest sequence in seconds")
    main(p.parse_args())
