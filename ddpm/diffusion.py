import torch
from torch.nn import functional as F


class Diffusion:
    def __init__(self, steps: int = 1000, device: str = "cpu"):
        self.steps = steps
        # The linear schedule is scaled to the familiar 1000-step DDPM schedule.
        scale = 1000 / steps
        betas = torch.linspace(scale * 1e-4, min(scale * 0.02, 0.999), steps, device=device)
        self.alpha_bar = torch.cumprod(1 - betas, dim=0)

    def training_loss(self, model, images):
        batch = images.size(0)
        t = torch.randint(self.steps, (batch,), device=images.device)
        noise = torch.randn_like(images)
        a = self.alpha_bar[t][:, None, None, None]
        noisy = a.sqrt() * images + (1 - a).sqrt() * noise
        return F.mse_loss(model(noisy, t), noise)

    @torch.no_grad()
    def sample(self, model, count: int, image_size: int = 64, sample_steps: int = 50, seed: int = 42):
        if not 1 <= sample_steps <= self.steps:
            raise ValueError("sample_steps must be between 1 and training steps")
        device = self.alpha_bar.device
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((count, 3, image_size, image_size), generator=generator, device=device)
        schedule = torch.linspace(self.steps - 1, 0, sample_steps, device=device).long().unique_consecutive()
        model.eval()
        for i, t in enumerate(schedule):
            a_t = self.alpha_bar[t]
            previous = schedule[i + 1] if i + 1 < len(schedule) else None
            a_prev = self.alpha_bar[previous] if previous is not None else torch.ones_like(a_t)
            times = torch.full((count,), int(t), device=device, dtype=torch.long)
            eps = model(x, times)
            predicted_clean = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            predicted_clean = predicted_clean.clamp(-1, 1)
            x = a_prev.sqrt() * predicted_clean + (1 - a_prev).sqrt() * eps
        return x.clamp(-1, 1)
