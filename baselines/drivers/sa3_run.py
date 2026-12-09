"""Stable Audio 3 audio-to-audio, one window at a time.

Run it with the Python environment of Stable Audio 3. The paper uses the model "medium" with 8 steps and the noise
strengths 0.5 and 0.7:
    python <this file> --model medium --noise 0.5 --out <output folder>
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import HEADER, Timer, add_arguments, load_windows, save_output  # noqa: E402

sys.path.insert(0, os.environ.get("STABLE_AUDIO_3_DIR", "stable-audio-3"))
import torch  # noqa: E402
import torchaudio  # noqa: E402
from stable_audio_3.loading_utils import load_diffusion_cond  # noqa: E402
from stable_audio_3.model import StableAudioModel  # noqa: E402
from stable_audio_3.model_configs import models  # noqa: E402

p = argparse.ArgumentParser()
add_arguments(p)
p.add_argument("--model", default="medium")
p.add_argument("--steps", type=int, default=8)
p.add_argument("--cfg", type=float, default=1.0)
p.add_argument("--noise", type=float, default=0.7, help="noise strength of the audio-to-audio start")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

config = models[a.model]
config_path, weights_path = config.resolve()
model_config = json.load(open(config_path))
for c in model_config["model"]["conditioning"]["configs"]:
    if c.get("type") == "t5gemma":
        c["config"]["repo_id"] = config.repo_id
net = load_diffusion_cond(model_config, weights_path, device="cuda", model_half=True)
net.use_lora = False
net.lora_names = []
model = StableAudioModel(net, model_config, "cuda", True)
timer = Timer(f"SA3 {a.model} noise {a.noise}")
for row in load_windows(a):
    start = time.time()
    wav, sr = torchaudio.load(row["in_wav"])
    audio = model.generate(prompt=HEADER + row["prompt"], duration=float(row["len_s"]), steps=a.steps, cfg_scale=a.cfg,
                           seed=a.seed, init_audio=(sr, wav), init_noise_level=a.noise)
    y = audio[0].cpu().to(torch.float32).numpy()
    save_output(a.out, row, y.T if y.ndim == 2 else y, model.model.sample_rate)
    timer.add(row, start)
timer.summary()
