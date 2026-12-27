"""Shared code for diffusion models (DDPM / DDIM): the noise schedule, the time embedding and the samplers.

Used by diffusion_2d_toy.py (2D points) and train_diffusion_images.py (images). Nothing here depends on
what the samples are: a sample can be a point (2,) or an image (C, H, W).

Notation: x_0 is a clean sample, x_1 ... x_T are noisier and noisier versions of it, x_T is (almost) pure noise.
alpha_t = 1 - beta_t and alpha_bar_t = alpha_1 * ... * alpha_t ("how much of x_0 is left").
"""
import math

import torch


class NoiseSchedule:
    """The fixed forward process: beta_t rises linearly from beta_start to beta_end.

    Steps are numbered t = 1 ... T as in the formulas; the arrays are indexed with t - 1.
    """

    def __init__(self, n_steps, beta_start, beta_end, device='cpu'):
        self.n_steps = n_steps
        self.betas = torch.linspace(beta_start, beta_end, n_steps, device=device)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def alpha_bar(self, t) -> torch.Tensor:
        """alpha_bar_t for a single step t = 0 ... T, with alpha_bar_0 = 1 (the clean data)."""
        return self.alpha_bars[t - 1] if t > 0 else torch.ones((), device=self.alpha_bars.device)

    def _per_sample(self, t, x) -> torch.Tensor:
        """alpha_bar_t of every sample, shaped to multiply x: (B,) -> (B, 1) for points, (B, 1, 1, 1) for images."""
        return self.alpha_bars[t - 1].view(-1, *[1] * (x.dim() - 1))

    def add_noise(self, x0, t, noise) -> torch.Tensor:
        """Closed form of the forward process: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps.

        :param x0: (torch.Tensor) clean samples (B, ...)
        :param t: (torch.Tensor) step of every sample (B,), values 1 ... T
        :param noise: (torch.Tensor) eps, same shape as x0
        """
        alpha_bar = self._per_sample(t, x0)
        return alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise

    def predict_x0(self, xt, t, predicted_noise) -> torch.Tensor:
        """The closed form solved for x_0: the model's guess of the clean sample, given its noise prediction."""
        alpha_bar = self._per_sample(t, xt)
        return (xt - (1 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()


def sinusoidal_embedding(t, dim) -> torch.Tensor:
    """Encodes the step t as sines and cosines of different frequencies, as the positions in a transformer.

    A plain number t would also work, but a network finds it hard to react to small changes of a single input.

    :param t: (torch.Tensor) steps (B,)
    :return: (torch.Tensor) embedding (B, dim)
    """
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = t.float().unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def sampling_timesteps(n_steps, sampling_steps) -> list:
    """The steps visited during sampling, from T down to 0.

    E.g. [200, 199, ..., 1, 0] for 200 sampling steps, or [200, 180, ..., 20, 0] for 10.
    """
    return torch.linspace(n_steps, 0, sampling_steps + 1).round().long().tolist()


def ddpm_step(schedule, x, t, predicted_noise, noise) -> torch.Tensor:
    """One DDPM step from x_t to x_{t-1}: remove part of the predicted noise, then add fresh noise.

    :param noise: (torch.Tensor | None) fresh noise z; None leaves it out (last step, or to see what it does)
    """
    beta, alpha, alpha_bar = schedule.betas[t - 1], schedule.alphas[t - 1], schedule.alpha_bars[t - 1]
    x = (x - beta / (1 - alpha_bar).sqrt() * predicted_noise) / alpha.sqrt()
    if noise is not None:
        x = x + beta.sqrt() * noise
    return x


def ddim_step(schedule, x, t, s, predicted_noise, eta, noise) -> torch.Tensor:
    """One DDIM step from x_t to x_s (s < t, also several steps at once).

    The clean sample x_0 and the noise are guessed, then mixed again with the closed form of the forward process
    at the lower noise level s. With eta = 0 the guessed noise is reused and no fresh noise is added.
    """
    alpha_bar_t, alpha_bar_s = schedule.alpha_bar(t), schedule.alpha_bar(s)
    predicted_x0 = (x - (1 - alpha_bar_t).sqrt() * predicted_noise) / alpha_bar_t.sqrt()
    # Part of the noise which is fresh instead of reused; eta = 1 is about as much as DDPM adds
    sigma = eta * ((1 - alpha_bar_s) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_s)).sqrt()
    return alpha_bar_s.sqrt() * predicted_x0 + (1 - alpha_bar_s - sigma ** 2).sqrt() * predicted_noise + sigma * noise


def clip_noise_prediction(schedule, x, t, predicted_noise, clip_range) -> torch.Tensor:
    """Clips the guessed clean sample x_0 to clip_range and returns the noise which fits the clipped x_0.

    A small error in the noise prediction becomes a large error in x_0 = (x_t - ...) / sqrt(alpha_bar_t)
    at high noise (sqrt(alpha_bar_T) is close to 0). Real images never leave [-1, 1], so the guess is clipped.
    Both samplers can then use the returned noise as if the model had predicted it.
    """
    alpha_bar = schedule.alpha_bar(t)
    predicted_x0 = ((x - (1 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()).clamp(*clip_range)
    return (x - alpha_bar.sqrt() * predicted_x0) / (1 - alpha_bar).sqrt()


@torch.no_grad()
def sample(model, schedule, n_samples, seed, sampler='ddpm', sampling_steps=None, eta=0.0, fresh_noise=True,
           start=None, sample_shape=(2,), keep_steps=None, clip_range=None) -> tuple:
    """Generates samples by running the reverse process from pure noise.

    :param model: called as model(x_t, t) and returns the predicted noise
    :param seed: (int) seed of the random numbers: the start (unless given) and the fresh noise of every step
    :param sampler: (str) 'ddpm' or 'ddim'
    :param sampling_steps: (int | None) number of model calls (DDIM only); None: every step, T
    :param eta: (float) DDIM only: amount of fresh noise, 0 (none) ... 1 (about as much as DDPM)
    :param fresh_noise: (bool) DDPM only: False leaves out the fresh noise of every step
    :param start: (torch.Tensor | None) starting noise x_T (n_samples, *sample_shape); None: drawn with the seed
    :param sample_shape: (tuple) shape of one sample, (2,) for a point, (C, H, W) for an image
    :param keep_steps: (iterable | None) steps t whose x_t are returned; None: every visited step.
        If a step is not visited (DDIM with few steps), the next lower visited step is kept instead.
    :param clip_range: (tuple | None) e.g. (-1, 1) for images: clip the guessed clean sample in every step,
        see clip_noise_prediction(); None: no clipping (the 2D toy)
    :return: (tuple) final samples x_0 (n_samples, *sample_shape), and dict t -> x_t of the kept steps (on the CPU)
    """
    model.eval()
    device = schedule.betas.device
    generator = torch.Generator().manual_seed(seed)
    # Drawn on the CPU: the same seed gives the same start on every device and for every sampler
    random_samples = lambda: torch.randn((n_samples, *sample_shape), generator=generator).to(device)
    timesteps = sampling_timesteps(schedule.n_steps, sampling_steps or schedule.n_steps)
    if sampler == 'ddpm' and len(timesteps) != schedule.n_steps + 1:
        raise ValueError('DDPM must visit every step; fewer sampling steps only work with DDIM')
    if keep_steps is None:
        keep = set(timesteps)
    else:
        keep = {max(visited for visited in timesteps if visited <= t) for t in keep_steps}

    x = random_samples() if start is None else start.to(device)
    kept = {timesteps[0]: x.cpu()} if timesteps[0] in keep else {}
    for t, s in zip(timesteps[:-1], timesteps[1:]):
        predicted_noise = model(x, torch.full((n_samples,), t, device=device))
        if clip_range is not None:
            predicted_noise = clip_noise_prediction(schedule, x, t, predicted_noise, clip_range)
        noise = random_samples()
        if sampler == 'ddpm':
            x = ddpm_step(schedule, x, t, predicted_noise, noise if fresh_noise and t > 1 else None)
        else:
            x = ddim_step(schedule, x, t, s, predicted_noise, eta, noise)
        if s in keep:
            kept[s] = x.cpu()
    return x.cpu(), kept


def describe_sampler(sampler, sampling_steps, eta, fresh_noise=True) -> str:
    if sampler == 'ddpm':
        return 'DDPM' + ('' if fresh_noise else ' without fresh noise')
    return f'DDIM, {sampling_steps} steps' + (f', eta = {eta:g}' if eta else '')
