"""Train the sound-effect completion model.

Usage:
    python train.py --devices 4 --batch_size 1 --accum 3 --steps 40000 --save_dir runs/sfxfill

A weights-only checkpoint is written every --milestone_every steps. The file last_full.ckpt also holds the optimizer
state and is overwritten every --full_every steps. Pass it to --resume to continue a run.
"""
import argparse
import json
import os
import random
from pathlib import Path

import pytorch_lightning as pl
import torch

from model import HintInpaintTrainer, load_model
from data import Captions, PrefixDataset, collate, load_hints, load_sequences


class FullStateCheckpoint(pl.callbacks.ModelCheckpoint):
    """Saves the full training state. The file is written under a temporary name and then renamed, so it is always complete."""

    def _save_checkpoint(self, trainer, filepath):
        tmp = filepath + ".tmp"
        trainer.save_checkpoint(tmp, self.save_weights_only)
        if trainer.is_global_zero:
            os.replace(tmp, filepath)
        trainer.strategy.barrier("full_state_checkpoint")
        self._last_global_step_saved = trainer.global_step
        self._last_checkpoint_saved = filepath


def seed_worker(seed):
    def init(worker_id):
        torch.manual_seed(seed + worker_id)
        random.seed(seed + worker_id)
    return init


def main(a):
    Path(a.save_dir).mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(Path(a.save_dir) / "args.json", "w"), indent=1)
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(a.seed, workers=True)

    device = torch.device("cuda" if a.devices == 1 and torch.cuda.is_available() else "cpu")
    model, config = load_model(a.model, device)
    model.model.to(torch.float32).requires_grad_(True).train()

    sequences = load_sequences("train", a.max_seq_s)
    dataset = PrefixDataset(sequences, model.pretransform.downsampling_ratio, Captions(a.captions), load_hints(a.hints), a.p_drop)
    print(f"{len(sequences)} sequences, {len(dataset)} training samples, {a.batch_size * a.devices * a.accum} samples per update", flush=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, drop_last=True,
                                         collate_fn=collate, worker_init_fn=seed_worker(a.seed))

    optimizer = {"diffusion": {"optimizer": {"type": "AdamW", "config": {"lr": a.lr, "weight_decay": a.weight_decay, "betas": [0.9, 0.95]}}}}
    module = HintInpaintTrainer(
        model, w_pad=a.w_pad, optimizer_configs=optimizer, cfg_dropout_prob=0.0, mask_loss_weight=0.0, mask_padding_attention=True,
        silence_extension_scale_seconds=0.0, use_ema=False, log_loss_info=False, pre_encoded=False,
        timestep_sampler="trunc_logit_normal", timestep_sampler_options={}, sample_rate=config.get("sample_rate", 44100),
        sample_size=config.get("sample_size"), log_every_n_steps=25, base_precision="bf16")

    loggers = [pl.loggers.CSVLogger(a.save_dir)]
    if a.wandb:
        loggers.append(pl.loggers.WandbLogger(project=a.wandb_project, name=a.wandb, save_dir=a.save_dir))
    callbacks = [
        pl.callbacks.ModelCheckpoint(every_n_train_steps=a.milestone_every, dirpath=a.save_dir, save_top_k=-1, save_weights_only=True),
        FullStateCheckpoint(every_n_train_steps=a.full_every, dirpath=a.save_dir, save_top_k=1, save_weights_only=False,
                            filename="last_full", monitor=None, enable_version_counter=False),
    ]
    trainer = pl.Trainer(
        devices=a.devices, accelerator="auto", strategy="ddp" if a.devices > 1 else "auto",
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true", accumulate_grad_batches=a.accum, max_steps=a.steps,
        logger=loggers, log_every_n_steps=1, callbacks=callbacks, default_root_dir=a.save_dir, num_sanity_val_steps=0)
    trainer.fit(module, loader, ckpt_path=a.resume)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save_dir", required=True, help="folder for checkpoints and logs")
    p.add_argument("--model", default="medium-base", help="Stable Audio 3 base model")
    p.add_argument("--captions", default=None, help="captions file, by default captions.jsonl in the dataset folder")
    p.add_argument("--hints", default=None, help="hints file, by default hints.json next to this script")
    p.add_argument("--max_seq_s", type=float, default=24.0, help="longest sequence in seconds")
    p.add_argument("--p_drop", type=float, default=0.2, help="probability of an empty text prompt")
    p.add_argument("--w_pad", type=float, default=0.25, help="loss weight of the silent padding inside a window to fill")
    p.add_argument("--devices", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=1, help="sequences per device")
    p.add_argument("--accum", type=int, default=3, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--milestone_every", type=int, default=2000)
    p.add_argument("--full_every", type=int, default=1000)
    p.add_argument("--resume", default=None, help="path of last_full.ckpt to continue a run")
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb", default=None, help="run name; logs to Weights & Biases when set")
    p.add_argument("--wandb_project", default="sfx-completion")
    main(p.parse_args())
