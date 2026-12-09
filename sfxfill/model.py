"""The model and its training step.

We start from Stable Audio 3 and train it through its inpainting input. This input takes a reference latent and a
one-channel mask. We give it the encoded reference waveform and the signed mask described in the paper.
"""
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("STABLE_AUDIO_3_DIR", str(HERE.parent / "stable-audio-3")))
sys.path.insert(0, str(HERE))
from safetensors.torch import load_file  # noqa: E402
from stable_audio_3.factory import create_diffusion_cond_from_config  # noqa: E402
from stable_audio_3.inference.sampling import truncated_logistic_normal_rescaled  # noqa: E402
from stable_audio_3.loading_utils import copy_state_dict  # noqa: E402
from stable_audio_3.model_configs import base_models  # noqa: E402
from stable_audio_3.training.diffusion import DiffusionCondTrainingWrapper  # noqa: E402
from data import frame_mask, frame_weights, mask_channel  # noqa: E402


def load_model(name, device):
    """Load a pretrained Stable Audio 3 base model in bfloat16. The autoencoder stays frozen."""
    if name not in base_models:
        raise ValueError(f"unknown model '{name}', choose one of {list(base_models)}")
    config_path, weights_path = base_models[name].resolve()
    with open(config_path) as f:
        config = json.load(f)
    model = create_diffusion_cond_from_config(config)
    copy_state_dict(model, load_file(weights_path))
    model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    if model.pretransform is not None:
        model.pretransform.enable_grad = False
    return model, config


def stack(metadata, key, device):
    return torch.stack([md[key] for md in metadata]).to(device)


class HintInpaintTrainer(DiffusionCondTrainingWrapper):
    """Flow-matching training with the reference waveform and the signed mask as inpainting input."""

    def __init__(self, model, w_pad=0.25, **kwargs):
        kwargs["inpainting_config"] = None  # the masks come from the dataset, not from random masking
        super().__init__(model, **kwargs)
        self.w_pad = w_pad

    def encode(self, target, metadata):
        """Encode the target and the reference. Return the target latent, the conditioning, the valid frames and the loss weights."""
        conditioning = self.diffusion.conditioner(metadata, self.device)
        self.diffusion.pretransform.to(self.device)
        dtype = next(self.diffusion.pretransform.parameters()).dtype
        with torch.no_grad():
            x0 = self.diffusion.pretransform.encode(target.to(dtype=dtype))
            reference = self.diffusion.pretransform.encode(stack(metadata, "reference", self.device).to(dtype=dtype))
        n_frames = x0.shape[-1]
        valid = torch.stack([md["padding_mask"][0] for md in metadata]).to(self.device)
        conditioning["inpaint_masked_input"] = [reference]
        conditioning["inpaint_mask"] = [mask_channel(stack(metadata, "given", self.device), stack(metadata, "hint", self.device), n_frames)]
        weights = frame_weights(stack(metadata, "generate", self.device), stack(metadata, "audible", self.device), valid, n_frames, self.w_pad)
        return x0, conditioning, frame_mask(valid, n_frames), weights

    def training_step(self, batch, batch_idx):
        target, metadata = batch
        x0, conditioning, valid_frames, weights = self.encode(target, metadata)
        t = 1 - truncated_logistic_normal_rescaled(target.shape[0]).to(self.device)
        if self.diffusion.dist_shift is not None:
            t = self.diffusion.dist_shift.shift(t, valid_frames.sum(dim=-1))
        noise = torch.randn_like(x0)
        noised = x0 * (1 - t)[:, None, None] + noise * t[:, None, None]
        velocity = noise - x0
        # The text is dropped in the dataset by an empty prompt, so the built-in conditioning dropout is off.
        output = self.diffusion(noised, t, cond=conditioning, cfg_dropout_prob=0.0, padding_mask=valid_frames)
        err = ((output.float() - velocity.float()) ** 2).mean(1)
        w = weights.float()
        loss = ((w * err).sum(1) / w.sum(1).clamp_min(1e-8)).mean()
        with torch.no_grad():
            sounding = (w > 0.99).float()
            padding = ((w > 0) & (w < 0.99)).float()
            log = {
                "train/loss": loss.detach(),
                "train/loss_sound": ((sounding * err).sum(1) / sounding.sum(1).clamp_min(1)).mean(),
                "train/loss_padding": ((padding * err).sum(1) / padding.sum(1).clamp_min(1)).mean(),
                "train/empty_text": torch.tensor(sum(md["prompt"] == "" for md in metadata) / target.shape[0]),
                "train/lr": self.trainer.optimizers[0].param_groups[0]["lr"],
            }
        self._staggered_logger.log(log, self)
        return loss
