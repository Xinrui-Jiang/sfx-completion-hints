"""Score generated sounds against the real sounds of the new skin.

Usage:
    python evaluate.py --arms ours=gen/test_k2 --out eval/test_k2.txt
    python evaluate.py --arms ours=gen/test_k2 editor=../baselines/out/editor --windows gen/test_k2 --out eval/compare.txt

Each arm is a name and a folder with files <id>__w<i>.wav. The window lists <id>.json are read from the folder given
by --windows, or from the folder of each arm. The row "copy-base" scores the base sound of every window as if it were
the output.

Metrics:
    mel    mean absolute difference of 48-band log-mel spectrograms, in dB
    mfcc   distance between the mean 20-dimensional MFCC vectors
    loud   absolute difference of the RMS level, in dB
    clap   cosine similarity of LAION-CLAP audio embeddings; higher is better
    onset  F1 score of detected onsets with a tolerance of 0.1 s; higher is better
"""
import argparse
import json
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import soundfile as sf
import torch
from scipy.stats import wilcoxon

from data import DATASET_DIR, SR, Sequence


def features(y):
    y = y.astype("float32")
    y = np.pad(y, (0, max(0, SR // 4 - len(y))))
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=512, n_mels=48, fmax=16000) + 1e-10)
    mfcc = librosa.feature.mfcc(S=mel, n_mfcc=20).mean(1)
    level = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-6)
    return mel, mfcc, level


class Clap:
    def __init__(self):
        from transformers import ClapModel, ClapProcessor
        self.model = ClapModel.from_pretrained("laion/larger_clap_general").eval().to("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = ClapProcessor.from_pretrained("laion/larger_clap_general")

    def __call__(self, y):
        y48 = librosa.resample(y.astype("float32"), orig_sr=SR, target_sr=48000)
        inputs = self.processor(audio=y48, sampling_rate=48000, return_tensors="pt")
        with torch.no_grad():
            e = self.model.get_audio_features(**{k: v.to(self.model.device) for k, v in inputs.items()})
        e = getattr(e, "audio_embeds", getattr(e, "pooler_output", e))
        return torch.nn.functional.normalize(e, dim=-1)[0].cpu().numpy()


def window_scores(out, real, clap):
    mel_o, mfcc_o, level_o = features(out)
    mel_r, mfcc_r, level_r = features(real)
    n = min(mel_o.shape[1], mel_r.shape[1])
    scores = dict(mel=float(np.abs(mel_o[:, :n] - mel_r[:, :n]).mean()), mfcc=float(np.linalg.norm(mfcc_o - mfcc_r)), loud=float(abs(level_o - level_r)))
    if clap is not None:
        scores["clap"] = float(clap(out) @ clap(real))
    return scores


def onset_times(y):
    if float(np.abs(y).max()) < 1e-6:
        return np.zeros(0)
    return librosa.onset.onset_detect(y=y.astype("float32"), sr=SR, units="time", backtrack=False)


def onset_f1(out, real):
    o, r = onset_times(out), onset_times(real)
    if len(o) == 0 and len(r) == 0:
        return 1.0
    if len(o) == 0 or len(r) == 0:
        return 0.0
    return float(mir_eval.onset.f_measure(np.asarray(r), np.asarray(o), window=0.1)[0])


def fit(y, n):
    """Cut or zero-pad a sound to n samples."""
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def main(a):
    manifest = {}
    for line in open(DATASET_DIR / "manifest_ability.jsonl"):
        rec = json.loads(line)
        manifest[rec["id"]] = rec
    clap = None if a.no_clap else Clap()
    arms = [x.split("=", 1) for x in a.arms]
    per_arm, onsets = {}, {}
    sequences = {}
    for name, folder in arms:
        folder = Path(folder)
        lists = sorted(Path(a.windows or folder).glob("*.json"))
        if not lists:
            raise SystemExit(f"no window lists <id>.json in {a.windows or folder}")
        rows, copy_rows, onset, copy_onset = {}, {}, [], []
        for jf in lists:
            rec = json.load(open(jf))
            sid = rec["id"]
            if sid not in sequences:
                sequences[sid] = Sequence(manifest[sid])
            seq = sequences[sid]
            scores, copy_scores = [], []
            for w in rec["windows"]:
                i = w["index"]
                wav = folder / f"{sid}__w{i}.wav"
                real = None if (w["known"] or w["empty"]) else seq.skin_audio(i)
                if real is None or not wav.exists():
                    continue
                out, sr = sf.read(str(wav), dtype="float32")
                if sr != SR:
                    raise SystemExit(f"{wav} has sample rate {sr}, expected {SR}")
                out = fit(out if out.ndim == 1 else out.mean(1), len(real))
                scores.append(window_scores(out, real, clap))
                onset.append(onset_f1(out, real))
                base = seq.base_audio(i)
                copy_scores.append(window_scores(base if base is not None else np.zeros_like(real), real, clap))
                if base is not None:
                    copy_onset.append(onset_f1(fit(base, len(real)), real))
            if scores:
                rows[sid] = {m: float(np.mean([s[m] for s in scores])) for m in scores[0]}
                copy_rows[sid] = {m: float(np.mean([s[m] for s in copy_scores])) for m in copy_scores[0]}
        if not rows:
            raise SystemExit(f"no scored windows for arm {name} in {folder}")
        per_arm[name], onsets[name] = rows, onset
        per_arm.setdefault("copy-base", copy_rows)
        onsets.setdefault("copy-base", copy_onset)

    metrics = ["mel", "mfcc", "loud"] + ([] if clap is None else ["clap"])
    lines = ["arm".ljust(24) + "".join(f"{m:>9s}" for m in metrics + ["onset"]) + "     n"]
    for name, rows in per_arm.items():
        cells = "".join(f"{np.mean([r[m] for r in rows.values()]):9.3f}" for m in metrics) + f"{np.mean(onsets[name]):9.3f}"
        lines.append(name.ljust(24) + cells + f"  {len(rows):4d}")
    ref = a.ref or arms[0][0]
    lines.append(f"\npaired differences per sequence against {ref}; a positive value means closer to the real sound than {ref}")
    for name, rows in per_arm.items():
        common = [s for s in rows if s in per_arm[ref]]
        if name == ref or len(common) < 5:
            continue
        parts = []
        for m in metrics:
            sign = -1.0 if m == "clap" else 1.0
            d = np.array([sign * (per_arm[ref][s][m] - rows[s][m]) for s in common])
            try:
                p_value = wilcoxon(d).pvalue
            except ValueError:
                p_value = float("nan")
            parts.append(f"{m} {d.mean():+.3f} (p {p_value:.2g})")
        lines.append(f"{name:24s} n={len(common):3d} | " + " | ".join(parts))
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    open(a.out, "w").write(text + "\n")
    json.dump(dict(per_sequence=per_arm, onset=onsets), open(str(Path(a.out).with_suffix(".json")), "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+", required=True, help="name=folder pairs")
    p.add_argument("--out", required=True, help="text file for the table; a .json file with the single scores is written next to it")
    p.add_argument("--windows", default=None, help="folder with the <id>.json window lists; by default the folder of each arm")
    p.add_argument("--ref", default=None, help="arm for the paired differences; by default the first arm")
    p.add_argument("--no_clap", action="store_true", help="skip the CLAP similarity")
    main(p.parse_args())
