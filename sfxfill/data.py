"""Data for sound-effect completion.

A sequence is the list of sounds that one ability plays on one skin. Every sound has a fixed time window, and the
same windows exist for the base skin. This module loads the sequences, builds the reference waveform and the masks
that the model receives, and defines the training dataset.
"""
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

DATASET_DIR = Path(os.environ.get("SFX_DATASET_DIR", "dataset"))
HINTS_PATH = Path(__file__).resolve().parent / "hints.json"
SR = 44100
GAP_S = 0.2  # silence between the base sequence and the timeline of the new skin
HEADER = "TrackType: SFX. Game ability sound effects."


def load_wav(path):
    """Read a wav file as mono float32 at 44.1 kHz."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        y = np.interp(np.linspace(0, len(y) - 1, int(round(len(y) * SR / sr))), np.arange(len(y)), y).astype("float32")
    return y


def _is_empty(window):
    return str(window.get("is_empty")).lower() == "true"


def _path(p):
    """Paths in the dataset files are relative to the dataset folder."""
    p = Path(p)
    return p if p.is_absolute() else DATASET_DIR / p


class Sequence:
    """The sounds of one ability on one skin, together with the windows of the base skin."""

    def __init__(self, rec):
        self.rec = rec
        self.id = rec["id"]
        self.split = rec["split"]
        self.dir = _path(rec["target"]).parent
        self.base_dir = _path(rec["source"]).parent
        timeline = json.load(open(_path(rec["target_timeline"])))
        base_windows = json.load(open(_path(rec["source_timeline"])))["windows"]
        self.T = float(timeline["duration_s"])
        self.windows = timeline["windows"]
        for w in self.windows:
            w["_empty"] = _is_empty(w)
            w["_start"] = int(round(float(w["start_s"]) * SR))
            w["_len"] = int(round(float(w["window_len_s"]) * SR))
            bi = w.get("base_window_index")
            w["_base"] = base_windows[int(bi)] if bi not in (None, "None", "") else None
        # windows that hold a sound on the new skin
        self.filled = [i for i, w in enumerate(self.windows) if not w["_empty"]]
        # windows that hold a sound on both the new skin and the base skin
        self.paired = [i for i in self.filled if self.windows[i]["_base"] is not None and not _is_empty(self.windows[i]["_base"])]

    @staticmethod
    def _read(folder, window):
        name = window.get("slot_wav")
        path = folder / name if name and name != "None" else None
        return load_wav(path) if path and path.exists() else None

    def skin_audio(self, i):
        """The sound of window i on the new skin, or None."""
        return self._read(self.dir, self.windows[i])

    def base_audio(self, i):
        """The sound of window i on the base skin, or None."""
        b = self.windows[i]["_base"]
        if b is None or _is_empty(b):
            return None
        return self._read(self.base_dir, b)


def load_sequences(split, max_seq_s=24.0):
    """Load the sequences of one split that are at most max_seq_s long and have a sound on both skins."""
    out = []
    for line in open(DATASET_DIR / "manifest_ability.jsonl"):
        rec = json.loads(line)
        if rec["split"] != split or float(rec["tgt_dur"]) > max_seq_s:
            continue
        seq = Sequence(rec)
        if seq.paired:
            out.append(seq)
    return out


def known_windows(seq, k):
    """Return the windows whose sounds are known, for a request of k known sounds.

    The known sounds are the first k sounds of the new skin, and at least one sound is always left to generate.
    If no window with a base sound would be left, the first such window is taken out of the known list.
    """
    known = seq.filled[:min(k, max(0, len(seq.filled) - 1))]
    if seq.paired and not any(i in seq.paired for i in range(len(seq.windows)) if i not in known):
        known = [i for i in known if i != seq.paired[0]]
    return known


class Captions:
    """The one-sentence descriptions, one per sequence."""

    def __init__(self, path=None):
        path = Path(path) if path else DATASET_DIR / "captions.jsonl"
        self.lines = {}
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            self.lines[rec["id"]] = (rec.get("prompt_line") or "").strip()

    def text(self, seq_id):
        """The text prompt of a sequence. A fixed header comes before the description."""
        line = self.lines.get(seq_id, "")
        return f"{HEADER} {line}" if line else HEADER


def load_hints(path=None):
    """Read a hints file. Return a map from sequence id to the list of hints, one per window."""
    raw = json.load(open(path or HINTS_PATH))["seqs"]
    return {k: [float(w["h"]) for w in sorted(v, key=lambda w: w["idx"])] for k, v in raw.items()}


def hint_values(seq, hints=None, const=None):
    """Return one hint per window. Only the hints of the windows to generate are used.

    The hints come from a hints file. When `const` is set, every window gets this value instead.
    """
    if const is not None:
        if not 0.0 <= const <= 1.0:
            raise ValueError("a hint must lie between 0 and 1")
        return [float(const)] * len(seq.windows)
    h = list(hints[seq.id])
    if len(h) != len(seq.windows):
        raise ValueError(f"{seq.id}: {len(h)} hints for {len(seq.windows)} windows")
    return h


def build_canvas(seq, known, ratio, hints=None):
    """Build the waveforms and masks for one sequence.

    The canvas is [base sequence | gap | timeline of the new skin]. All arrays have the canvas length, which is a
    multiple of the latent stride `ratio`. Returned tensors:
      target     the training target, with the real sounds of the new skin on the timeline
      reference  the waveform that the model receives, with only the known sounds on the timeline
      given      1 where the reference holds given audio, which is the base sequence and the known windows
      generate   1 inside the windows that the model must fill
      audible    1 where a window to fill actually holds sound, as opposed to the silence that pads the window
      hint       the hint of each window to fill, constant inside the window
      valid      1 on real canvas samples, 0 on the padding that rounds the length up
    `spans` lists the start, the end and the known flag of every window in canvas samples, and `offset` is the start
    of the timeline of the new skin.
    """
    n_seq = int(math.ceil(seq.T * SR / ratio) * ratio)
    known = set(known)
    skin = np.zeros(n_seq, "float32")
    base = np.zeros(n_seq, "float32")
    audible = np.zeros(n_seq, "float32")
    for i, w in enumerate(seq.windows):
        s, length = w["_start"], w["_len"]
        y = seq.skin_audio(i)
        if y is not None:
            n = min(len(y), length, n_seq - s)
            skin[s:s + n] = y[:n]
            if i not in known:
                audible[s:s + n] = 1
        b = seq.base_audio(i)
        if b is not None:
            n = min(len(b), length, n_seq - s)
            base[s:s + n] = b[:n]

    given = np.zeros(n_seq, "float32")
    reference = np.zeros(n_seq, "float32")
    generate = np.zeros(n_seq, "float32")
    hint = np.zeros(n_seq, "float32")
    valid = np.zeros(n_seq, "float32")
    valid[:int(seq.T * SR)] = 1
    spans = []
    for i, w in enumerate(seq.windows):
        s, e = w["_start"], min(w["_start"] + w["_len"], n_seq)
        if i in known:
            given[s:e] = 1
            reference[s:e] = skin[s:e]
        else:
            generate[s:e] = 1
            if hints is not None:
                hint[s:e] = float(hints[i])
        spans.append((s, e, i in known))

    gap = int(GAP_S * SR)
    n = int(math.ceil((2 * n_seq + gap) / ratio) * ratio)
    offset = n_seq + gap

    def place(first, second):
        out = np.zeros(n, "float32")
        if first is not None:
            out[:len(first)] = first
        out[offset:offset + n_seq] = second
        return torch.from_numpy(out)

    base_valid = valid[:int(seq.T * SR)]
    canvas = dict(
        target=place(base, skin).unsqueeze(0).repeat(2, 1),
        reference=place(base, reference).unsqueeze(0).repeat(2, 1),
        given=place(base_valid, given),
        generate=place(None, generate),
        audible=place(None, audible),
        hint=place(None, hint),
        valid=place(base_valid, valid),
        seconds_total=float(math.ceil(n / SR)),
        spans=[(s + offset, e + offset, k) for s, e, k in spans],
        offset=offset,
    )
    return canvas


class PrefixDataset(torch.utils.data.Dataset):
    """One training sample for every sequence and every number k of known sounds.

    The known sounds are the first k sounds of the new skin. k runs from zero up to one less than the number of
    sounds, as long as a window with a base sound is left to generate. The text is replaced by an empty string
    with probability p_drop, so that the model also learns the unconditional case used by text guidance.
    """

    def __init__(self, sequences, ratio, captions, hints, p_drop=0.2):
        self.sequences, self.ratio, self.captions, self.hints, self.p_drop = sequences, ratio, captions, hints, p_drop
        self.pairs = []
        for i, seq in enumerate(sequences):
            for k in range(len(seq.filled)):
                rest = [j for j in range(len(seq.windows)) if j not in seq.filled[:k]]
                if any(j in seq.paired for j in rest):
                    self.pairs.append((i, k))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, n):
        i, k = self.pairs[n]
        seq = self.sequences[i]
        known = seq.filled[:k]
        c = build_canvas(seq, known, self.ratio, hint_values(seq, self.hints))
        prompt = "" if random.random() < self.p_drop else self.captions.text(seq.id)
        meta = {"prompt": prompt, "seconds_total": c["seconds_total"], "padding_mask": [c["valid"]], "id": seq.id, "known": known}
        meta.update({key: c[key] for key in ("reference", "given", "generate", "audible", "hint")})
        return c["target"], meta


def collate(batch):
    """Pad every item with zeros to the longest canvas of the batch. The metadata stays a list of dicts."""
    n = max(target.shape[-1] for target, _ in batch)
    targets, metas = [], []
    for target, meta in batch:
        def pad(x, extra=n - target.shape[-1]):
            return torch.nn.functional.pad(x, (0, extra))
        meta = dict(meta)
        meta["padding_mask"] = [pad(meta["padding_mask"][0])]
        for key in ("reference", "given", "generate", "audible", "hint"):
            meta[key] = pad(meta[key])
        targets.append(pad(target))
        metas.append(meta)
    return torch.stack(targets), metas


def frame_mask(x, n_frames):
    """Turn a sample-level mask (B, T) into a latent-frame mask (B, L). A frame is set if any of its samples is set."""
    return torch.nn.functional.adaptive_max_pool1d(x.float().unsqueeze(1), n_frames).squeeze(1) > 0.5


def mask_channel(given, hint, n_frames):
    """The signed mask (B, 1, L): +1 on given audio, minus the hint on each window to fill, and 0 elsewhere."""
    g = frame_mask(given, n_frames).float()
    h = torch.nn.functional.adaptive_max_pool1d(hint.float().unsqueeze(1), n_frames).squeeze(1)
    return (g - (1 - g) * h).unsqueeze(1)


def frame_weights(generate, audible, valid, n_frames, w_pad=0.25):
    """Loss weights (B, L). Inside the windows to fill, frames with sound weigh 1 and silent padding weighs w_pad.

    All other frames weigh 0, so the loss covers only what the model must generate.
    """
    inside = (torch.nn.functional.adaptive_max_pool1d(generate.unsqueeze(1), n_frames).squeeze(1) > 1e-3) & frame_mask(valid, n_frames)
    sounding = frame_mask(audible, n_frames)
    return torch.where(inside & sounding, 1.0, torch.where(inside, w_pad, 0.0)).to(generate.dtype)
