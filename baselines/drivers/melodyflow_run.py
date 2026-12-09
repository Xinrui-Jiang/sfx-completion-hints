"""MelodyFlow, one window at a time.

Run it with a Python environment that has audiocraft with MelodyFlow:
    python <this file> --out <output folder>
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import HEADER, Timer, add_arguments, load_windows, save_output  # noqa: E402

from audiocraft.data.audio import audio_read  # noqa: E402
from audiocraft.data.audio_utils import convert_audio  # noqa: E402
from audiocraft.models import MelodyFlow  # noqa: E402

p = argparse.ArgumentParser()
add_arguments(p)
p.add_argument("--steps", type=int, default=25)
p.add_argument("--flowstep", type=float, default=0.0)
a = p.parse_args()

model = MelodyFlow.get_pretrained("facebook/melodyflow-t24-30secs")
model.set_editing_params(solver="euler", steps=a.steps, target_flowstep=a.flowstep, regularize=True, lambda_kl=0.2)
timer = Timer("MelodyFlow")
for row in load_windows(a):
    start = time.time()
    wav, sr = audio_read(row["in_wav"])
    if wav.dim() == 2:
        wav = wav[None]
    tokens = model.encode_audio(convert_audio(wav, sr, 48000, 2).to(model.device))
    out = model.edit(prompt_tokens=tokens, descriptions=[HEADER + row["prompt"]], src_descriptions=[""], progress=False, return_tokens=False)
    save_output(a.out, row, out.detach().cpu().float()[0].numpy(), model.sample_rate)
    timer.add(row, start)
timer.summary()
