from __future__ import annotations

from typing import Generator, Optional

import torch
from diffusers import DDPMPipeline


def load_cifar10_diffusion(device: str = "cuda:0", dtype: torch.dtype = torch.float16) -> DDPMPipeline:
    pipe = DDPMPipeline.from_pretrained("google/ddpm-cifar10-32", torch_dtype=dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def sample_synthetic_images(
    pipe: DDPMPipeline,
    *,
    num_images: int,
    batch_size: int = 256,
    num_inference_steps: int = 1000,
    seed: Optional[int] = None,
) -> torch.Tensor:
    remaining = num_images
    outputs = []
    generator = torch.Generator(device=pipe.device).manual_seed(seed or 0)
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        out = pipe(
            batch_size=cur_bs,
            num_inference_steps=num_inference_steps,
            output_type="pt",
            generator=generator,
        ).images
        if not torch.is_tensor(out):
            out = torch.from_numpy(out)
        if out.ndim == 4 and out.shape[1] != 3:
            out = out.permute(0, 3, 1, 2)
        outputs.append(out.to(torch.float32))
        remaining -= cur_bs
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def diffusion_project(
    pipe: DDPMPipeline,
    images: torch.Tensor,
    *,
    strength: float = 0.5,
    num_inference_steps: int = 1000,
    batch_size: int = 256,
) -> torch.Tensor:
    device = pipe.device
    scheduler = pipe.scheduler
    scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = scheduler.timesteps
    strength = min(max(strength, 0.0), 0.999)
    start_index = min(int(strength * len(timesteps)), len(timesteps) - 1)
    projected = []

    def _project_chunk(chunk: torch.Tensor) -> torch.Tensor:
        chunk = chunk.to(device=device, dtype=pipe.unet.dtype)
        chunk = chunk * 2.0 - 1.0
        noise = torch.randn_like(chunk)
        t_start = timesteps[start_index]
        noisy = scheduler.add_noise(chunk, noise, t_start)
        for t in timesteps[start_index:]:
            model_output = pipe.unet(noisy, t).sample
            noisy = scheduler.step(model_output, t, noisy).prev_sample
        noisy = (noisy / 2 + 0.5).clamp(0, 1).float()
        return noisy.cpu()

    for start in range(0, images.shape[0], batch_size):
        end = start + batch_size
        projected.append(_project_chunk(images[start:end]))
    return torch.cat(projected, dim=0)
