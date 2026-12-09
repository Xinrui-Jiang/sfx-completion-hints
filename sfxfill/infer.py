"""Generate the missing sounds of a split with a trained model.

Usage:
    python infer.py --ckpt runs/sfxfill/<checkpoint>.ckpt --split test --k 2 --out_dir gen/test_k2

For every sequence the script writes one file <id>__w<i>.wav for every generated window i, the file <id>__full.wav
with the whole timeline of the new skin, and <id>.json with the list of windows. In the full timeline the known
sounds are the original files and the other windows hold the generated sounds. evaluate.py reads this folder.

The hints come from the hints file. With --const_hint every sound to generate gets the same value instead, which
needs no audio of the new skin.

Text guidance with strength s_T follows the paper. The model is called with and without the text, and the velocity is
    v = v(no text) + s_T * (v(text) - v(no text)).
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import soundfile as sf
import torch

import model as _model  # noqa: F401  sets the import path of Stable Audio 3
from stable_audio_3 import StableAudioModel
from data import SR, Captions, build_canvas, frame_mask, hint_values, known_windows, load_hints, load_sequences, mask_channel


def id_hash(text, digits=8):
    return int(hashlib.sha1(text.encode()).hexdigest()[:digits], 16)


def load_checkpoint(net, path):
    """Load the fine-tuned transformer weights from a checkpoint written by train.py."""
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    state = {k[len("diffusion."):]: v for k, v in state.items() if k.startswith("diffusion.")}
    result = net.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if k.startswith("model.")]
    if result.unexpected_keys or missing:
        raise RuntimeError(f"{path} does not match the model: unexpected {result.unexpected_keys[:3]}, missing {missing[:3]}")


def conditioning(net, canvas, prompt, device, dtype):
    """Build the model inputs for one canvas and one text prompt. Return the inputs, the valid frames and the latent length."""
    reference = net.pretransform.encode(canvas["reference"].unsqueeze(0).to(device, dtype))
    n_frames = reference.shape[-1]
    valid = frame_mask(canvas["valid"].unsqueeze(0).to(device), n_frames)
    cond = net.conditioner([{"prompt": prompt, "seconds_total": canvas["seconds_total"]}], device)
    cond["inpaint_masked_input"] = [reference]
    cond["inpaint_mask"] = [mask_channel(canvas["given"].unsqueeze(0).to(device), canvas["hint"].unsqueeze(0).to(device), n_frames)]
    inputs = {k: (v.to(torch.bfloat16) if torch.is_tensor(v) else v) for k, v in net.get_conditioning_inputs(cond).items()}
    return inputs, valid, n_frames


def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    captions = Captions(a.captions)
    hints = None if a.const_hint is not None else load_hints(a.hints)
    sequences = load_sequences(a.split, a.max_seq_s)
    random.Random(7).shuffle(sequences)
    sequences = [s for s in sequences if s.id in set(a.ids.split(","))] if a.ids else sequences[:a.n]

    net = StableAudioModel.from_pretrained(a.model, device=str(device), model_half=False).model
    load_checkpoint(net, a.ckpt)
    net.model.to(torch.bfloat16).eval()
    dtype = next(net.pretransform.parameters()).dtype
    ratio = net.pretransform.downsampling_ratio

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hint_name = "file" if a.const_hint is None else f"constant {a.const_hint}"
    print(f"{a.split}: {len(sequences)} sequences, k={a.k}, s_T={a.s_t}, steps={a.steps}, hints={hint_name}", flush=True)

    def velocity(x, t, inputs, valid):
        return net.model(x, t, **inputs, padding_mask=valid, cfg_dropout_prob=0.0)

    with torch.inference_mode():
        for n, seq in enumerate(sequences):
            if (out / f"{seq.id}.json").exists():
                continue
            known = known_windows(seq, a.k)
            h = hint_values(seq, hints, a.const_hint)
            canvas = build_canvas(seq, known, ratio, h)
            with_text, valid, n_frames = conditioning(net, canvas, captions.text(seq.id), device, dtype)
            without_text, _, _ = conditioning(net, canvas, "", device, dtype)

            generator = torch.Generator(device=device).manual_seed(a.seed + id_hash(seq.id) % 2_000_000_000)
            x = torch.randn(1, net.io_channels, n_frames, device=device, dtype=torch.bfloat16, generator=generator)
            times = torch.linspace(1.0, 0, a.steps + 1, device=device)
            if net.sampling_dist_shift is not None:
                times = net.sampling_dist_shift.shift(times, valid.sum(dim=-1).repeat(len(times)))
            for step in range(a.steps):
                t = times[step].expand(1)
                v = velocity(x, t, with_text, valid)
                if a.s_t != 1.0:
                    v_empty = velocity(x, t, without_text, valid)
                    v = v_empty + a.s_t * (v - v_empty)
                x = x + v * (times[step + 1] - times[step])

            audio = net.pretransform.decode(x.to(dtype)).to(torch.float32).clamp(-1, 1)[0].mean(0).cpu().numpy()
            full = audio.copy()
            given = canvas["reference"][0].numpy()
            record = dict(id=seq.id, known=known, k=len(known), s_t=a.s_t, steps=a.steps, const_hint=a.const_hint, windows=[])
            for i, (start, end, is_known) in enumerate(canvas["spans"]):
                w = seq.windows[i]
                record["windows"].append(dict(index=i, known=is_known, empty=w["_empty"], start_s=float(w["start_s"]),
                                              window_len_s=float(w["window_len_s"]), hint=None if is_known else float(h[i])))
                if is_known:
                    full[start:end] = given[start:end]
                else:
                    sf.write(str(out / f"{seq.id}__w{i}.wav"), audio[start:end], SR)
            offset = canvas["offset"]
            sf.write(str(out / f"{seq.id}__full.wav"), full[offset:offset + int(seq.T * SR)], SR)
            json.dump(record, open(out / f"{seq.id}.json", "w"), indent=1)
            if (n + 1) % 10 == 0:
                print(f"{n + 1}/{len(sequences)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint written by train.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model", default="medium-base", help="Stable Audio 3 base model")
    p.add_argument("--split", default="test")
    p.add_argument("--k", type=int, default=2, help="number of known sounds of the new skin")
    p.add_argument("--n", type=int, default=1000, help="largest number of sequences")
    p.add_argument("--ids", default=None, help="comma-separated sequence ids; overrides --n")
    p.add_argument("--max_seq_s", type=float, default=24.0, help="longest sequence in seconds")
    p.add_argument("--steps", type=int, default=25, help="Euler steps")
    p.add_argument("--s_t", type=float, default=2.0, help="text guidance strength")
    p.add_argument("--const_hint", type=float, default=None, help="give this hint to every sound to generate instead of reading the hints file")
    p.add_argument("--hints", default=None, help="hints file, by default hints.json next to this script")
    p.add_argument("--captions", default=None, help="captions file, by default captions.jsonl in the dataset folder")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
