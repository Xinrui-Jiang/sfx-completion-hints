"""DirectAudioEdit on the AudioLDM2 backbone, one window at a time.

Run it from the code folder of DirectAudioEdit, with the Python environment of that editor:
    python <this file> --out <output folder>
"""
import argparse
import math
import os
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import BASELINES_DIR, HEADER, Timer, add_arguments, load_windows, read_wav, save_output  # noqa: E402

sys.path.insert(0, os.path.join(BASELINES_DIR, "DirectAudioEdit/code"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import main_run  # noqa: E402
from models import load_model  # noqa: E402

p = argparse.ArgumentParser()
add_arguments(p)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--cfg_src", type=float, default=3.0)
p.add_argument("--cfg_tar", type=float, default=12.0)
a = p.parse_args()

SOURCE_PROMPT = "a video game ability sound effect"
device = "cuda:0"
main_run.device = device
main_run.ldm_stable = load_model("cvssp/audioldm2", device, a.steps)
timer = Timer("DirectAudioEdit")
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
    args = SimpleNamespace(seed=42, init_aud=path, cfg_src=[a.cfg_src], cfg_tar=[a.cfg_tar], num_diffusion_steps=a.steps,
                           target_prompt=[HEADER + row["prompt"]], source_prompt=[SOURCE_PROMPT], target_neg_prompt=[""], tstart=[a.steps],
                           results_path=tmp, cutoff_points=None, mode="direct_audio_edit", fix_alpha=0.1, fixnoise=False,
                           daedit_guidance_strategy="cos", n_avg=1, fe_ver="v1", interval=0, device_num=0, model_id="cvssp/audioldm2")
    main_run.daedit(args, save_name="out.wav")
    out, out_sr = read_wav(os.path.join(tmp, "out.wav"))
    save_output(a.out, row, out, out_sr)
    timer.add(row, start)
timer.summary()
