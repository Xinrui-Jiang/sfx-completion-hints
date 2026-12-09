"""SAO-Instruct, one window at a time.

Run it from the folder of SAO-Instruct, with the Python environment of that editor:
    python <this file> --out <output folder>
"""
import argparse
import math
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import BASELINES_DIR, Timer, add_arguments, load_windows, read_wav, save_output  # noqa: E402

sys.path.insert(0, os.path.join(BASELINES_DIR, "sao-instruct"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from model.sao_instruct import SAOInstruct  # noqa: E402

p = argparse.ArgumentParser()
add_arguments(p)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--cfg", type=float, default=6.0)
p.add_argument("--noise", type=float, default=4.0)
a = p.parse_args()

model = SAOInstruct.from_pretrained("disco-eth/sao-instruct").eval().to("cuda")
timer = Timer("SAO-Instruct")
tmp = tempfile.mkdtemp()
for row in load_windows(a):
    start = time.time()
    # the editor works on whole seconds, so the input is padded to the next full second
    y, sr = read_wav(row["in_wav"])
    n = int(math.ceil(row["len_s"]) * sr)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    path = os.path.join(tmp, "in.wav")
    sf.write(path, y, sr)
    clips = model.edit_audio(instructions=[f"Make it sound like: {row['prompt']}"], audio_path=path, encode_audio=True,
                             encoded_audio_noise=a.noise, cfg_scale=a.cfg, steps=a.steps, seed=42)
    save_output(a.out, row, clips[0].detach().cpu().float().numpy(), model.sample_rate)
    timer.add(row, start)
timer.summary()
