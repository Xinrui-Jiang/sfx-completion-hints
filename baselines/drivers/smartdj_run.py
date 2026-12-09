"""SmartDJ-Editor, one window at a time.

Run it from the folder of SmartDJ, with the Python environment of that editor:
    python <this file> --out <output folder>
"""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import BASELINES_DIR, Timer, add_arguments, load_windows, read_wav, save_output  # noqa: E402

ROOT = os.path.join(BASELINES_DIR, "SmartDJ")
sys.path.insert(0, ROOT)
from editor_demo import load_editor_models, model_inference  # noqa: E402

p = argparse.ArgumentParser()
add_arguments(p)
p.add_argument("--steps", type=int, default=50)
p.add_argument("--guidance", type=float, default=4.0)
a = p.parse_args()

models = load_editor_models(diffusion_ckpt="pretrained_models/smartdj_editor.pt", autoencoder_ckpt="pretrained_models/24k_mono_latent64.ckpt",
                            diffusion_config_path="config/diffusion/AudioEdit.yaml", autoencoder_config_path="config/vae/24k_mono_latent64.json")
timer = Timer("SmartDJ")
tmp = tempfile.mkdtemp()
for row in load_windows(a):
    start = time.time()
    # the editor takes instructions in a fixed grammar; this one asks for a change of timbre
    instruction = f"change timbre to {row['prompt']} at the front"
    model_inference(target_path=row["in_wav"], instruction=instruction, models=models, output_path=os.path.join(tmp, "o.wav"),
                    ddim_steps=a.steps, eta=0.8, guidance_scale=a.guidance, guidance_rescale=0.8)
    y, sr = read_wav(os.path.join(tmp, "edit_o.wav"))
    save_output(a.out, row, y, sr)
    timer.add(row, start)
timer.summary()
