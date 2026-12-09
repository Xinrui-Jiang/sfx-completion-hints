"""ZETA, the DDPM-inversion editor of AudioEditingCode, on the AudioLDM2 backbone, one window at a time.

Run it from the code folder of AudioEditingCode, with the Python environment of that editor:
    python <this file> --out <output folder>
"""
import argparse
import math
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import BASELINES_DIR, HEADER, Timer, add_arguments, load_windows, read_wav, save_output  # noqa: E402

sys.path.insert(0, os.path.join(BASELINES_DIR, "AudioEditingCode/code"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from ddm_inversion.inversion_utils import inversion_forward_process, inversion_reverse_process  # noqa: E402
from models import load_model  # noqa: E402
from utils import load_audio, set_reproducability  # noqa: E402

p = argparse.ArgumentParser()
add_arguments(p)
p.add_argument("--steps", type=int, default=200)
p.add_argument("--tstart", type=int, default=100)
p.add_argument("--cfg_src", type=float, default=3.0)
p.add_argument("--cfg_tar", type=float, default=12.0)
a = p.parse_args()

SOURCE_PROMPT = "a video game ability sound effect"
device = "cuda:0"
ldm = load_model("cvssp/audioldm2", device, a.steps, token=None)
tstart = torch.tensor([a.tstart], dtype=torch.int)
skip = a.steps - tstart
timer = Timer("ZETA")
tmp = tempfile.mkdtemp()
for row in load_windows(a):
    start = time.time()
    # AudioLDM2 needs a length that is a multiple of 2.5 s
    y, sr = read_wav(row["in_wav"])
    n = int(round(math.ceil(row["len_s"] / 2.5) * 2.5 * sr))
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    if float(np.max(np.abs(y))) < 1e-6:
        # a window without a base sound gives the editor nothing to edit, so the output is silence
        save_output(a.out, row, np.zeros(row["n"], "float32"), sr)
        continue
    path = os.path.join(tmp, "in.wav")
    sf.write(path, y, sr, subtype="PCM_16")
    set_reproducability(42, extreme=False)
    x0, out_sr, duration = load_audio(path, ldm.get_fn_STFT(), device=device, stft=True, model_sr=ldm.get_sr())
    with torch.inference_mode():
        w0 = ldm.vae_encode(x0)
        _, zs, wts, extra = inversion_forward_process(ldm, w0, etas=1.0, prompts=[SOURCE_PROMPT], cfg_scales=[a.cfg_src], prog_bar=False,
                                                      num_inference_steps=a.steps, cutoff_points=None, numerical_fix=True, duration=duration)
        w0, _ = inversion_reverse_process(ldm, xT=wts, tstart=tstart, fix_alpha=0.1, etas=1.0, prompts=[HEADER + row["prompt"]], neg_prompts=[""],
                                          cfg_scales=[a.cfg_tar], prog_bar=False, zs=zs[:int(a.steps - min(skip))], cutoff_points=None,
                                          duration=duration, extra_info=extra)
        x0_dec = ldm.vae_decode(w0)
        if x0_dec.dim() < 4:
            x0_dec = x0_dec[None, :, :, :]
        with torch.no_grad():
            audio = ldm.decode_to_mel(x0_dec)
    save_output(a.out, row, audio.detach().cpu().float().numpy().reshape(-1), out_sr)
    timer.add(row, start)
timer.summary()
