"""Diffusion in 2D: the smallest possible DDPM (Denoising Diffusion Probabilistic Model).

Instead of images, the data are points in the plane (e.g. a spiral), and the model is a small MLP.
Everything else is exactly what an image diffusion model does.

Notation: x_0 is a data point, x_1 ... x_T are noisier and noisier versions of it, x_T is (almost) pure noise.

Forward process (fixed, nothing is learned): in every step a little noise is added,
    x_t = sqrt(1 - beta_t) * x_{t-1} + sqrt(beta_t) * z,          z ~ N(0, I)
With alpha_t = 1 - beta_t and alpha_bar_t = alpha_1 * ... * alpha_t ("how much of x_0 is left"),
this has a closed form which jumps from x_0 directly to any step t:
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,  eps ~ N(0, I)

Training: take a data point x_0, a random step t and noise eps, build x_t with the closed form,
and train the model to predict eps from (x_t, t). The loss is a plain MSE.

Sampling: start with pure noise x_T ~ N(0, I) and go backwards, t = T, ..., 1:
    x_{t-1} = (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_model(x_t, t)) / sqrt(alpha_t) + sqrt(beta_t) * z
with fresh noise z ~ N(0, I) in every step (z = 0 in the last step).

Figures (in the run directory, as SVG by default, see --figure-format):
- process: top row the forward process (data -> noise), bottom row sampling (noise -> data)
- trajectories: the paths of some individual points during sampling
- x0_predictions: noisy points x_t and the model's guess of the clean point x_0 made from them.
  At high noise the guesses move towards the mean of the data: the same averaging as in train_text_to_image.py.
- loss: training loss
"""
import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from captioning import create_run
from my_utils import log_message


# Axis range of all scatter plots (the data are normalized to standard deviation 1)
PLOT_LIMIT = 3.5


def make_data(name, n_points, seed) -> torch.Tensor:
    """Returns n_points 2D points of shape (n_points, 2), normalized to mean 0 and standard deviation 1.

    :param name: (str) 'spiral', 'gaussians' (8 small clusters on a circle) or 'moons' (two half circles)
    """
    rng = np.random.default_rng(seed)
    if name == 'spiral':
        # sqrt() spreads the points evenly along the spiral (the outer turns are longer)
        theta = np.sqrt(rng.uniform(size=n_points)) * 4 * np.pi
        points = np.stack([theta * np.cos(theta), theta * np.sin(theta)], axis=1)
        points += rng.normal(scale=0.3, size=points.shape)
    elif name == 'gaussians':
        angles = rng.integers(0, 8, size=n_points) * (2 * np.pi / 8)
        points = 2 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        points += rng.normal(scale=0.1, size=points.shape)
    elif name == 'moons':
        angles = rng.uniform(0, np.pi, size=n_points)
        upper = rng.uniform(size=n_points) < 0.5
        points = np.where(
            upper[:, None],
            np.stack([np.cos(angles), np.sin(angles)], axis=1),
            np.stack([1 - np.cos(angles), 0.5 - np.sin(angles)], axis=1),
        )
        points += rng.normal(scale=0.05, size=points.shape)
    else:
        raise ValueError(f'Unknown data set: {name}')
    points = (points - points.mean(axis=0)) / points.std()
    return torch.tensor(points, dtype=torch.float32)


class NoiseSchedule:
    """The fixed forward process: beta_t rises linearly from beta_start to beta_end.

    Steps are numbered t = 1 ... T as in the formulas; the arrays are indexed with t - 1.
    """

    def __init__(self, n_steps, beta_start, beta_end):
        self.n_steps = n_steps
        self.betas = torch.linspace(beta_start, beta_end, n_steps)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x0, t, noise) -> torch.Tensor:
        """Closed form of the forward process: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps.

        :param x0: (torch.Tensor) clean points (B, 2)
        :param t: (torch.Tensor) step of every point (B,), values 1 ... T
        :param noise: (torch.Tensor) eps (B, 2)
        """
        alpha_bar = self.alpha_bars[t - 1].unsqueeze(1)
        return alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise

    def predict_x0(self, xt, t, predicted_noise) -> torch.Tensor:
        """The closed form solved for x_0: the model's guess of the clean point, given its noise prediction."""
        alpha_bar = self.alpha_bars[t - 1].unsqueeze(1)
        return (xt - (1 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()


def sinusoidal_embedding(t, dim) -> torch.Tensor:
    """Encodes the step t as sines and cosines of different frequencies, as the positions in a transformer.

    A plain number t would also work, but an MLP finds it hard to react to small changes of a single input.

    :param t: (torch.Tensor) steps (B,)
    :return: (torch.Tensor) embedding (B, dim)
    """
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = t.float().unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class NoisePredictor(nn.Module):
    """MLP which predicts the noise eps from a noisy point x_t and its step t.

    The time embedding is added to the hidden features, which is the same way image diffusion models
    (and, later, the text conditioning) inject t into a UNet.
    """

    def __init__(self, hidden_dim=128, n_layers=3, time_dim=32):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.input = nn.Linear(2, hidden_dim)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)) for _ in range(n_layers)
        )
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2))

    def forward(self, xt, t):
        h = self.input(xt) + self.time_mlp(sinusoidal_embedding(t, self.time_dim))
        for block in self.blocks:
            # Residual connections make the deeper MLP easier to train
            h = h + block(h)
        return self.output(h)


def train(model, schedule, data, args, log_file) -> list:
    """Trains the noise predictor. Returns the loss of every training step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    losses = []
    model.train()
    for step in range(1, args.train_steps + 1):
        x0 = data[torch.randint(len(data), (args.batch_size,), generator=generator)]
        # Every point gets its own random step t and its own noise
        t = torch.randint(1, schedule.n_steps + 1, (args.batch_size,), generator=generator)
        noise = torch.randn(x0.shape, generator=generator)
        xt = schedule.add_noise(x0, t, noise)
        loss = F.mse_loss(model(xt, t), noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % args.log_every == 0:
            log_message(log_file, f'Step {step:6d} | Loss: {np.mean(losses[-args.log_every:]):.4f}')
    return losses


@torch.no_grad()
def sample(model, schedule, n_samples, seed, keep_steps=()) -> tuple:
    """Generates points by running the reverse process from pure noise.

    :param keep_steps: (iterable) steps t whose x_t are returned, e.g. (T, T // 2, 0)
    :return: (tuple) final points x_0 (n_samples, 2), and dict t -> x_t for every t in keep_steps
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((n_samples, 2), generator=generator)
    kept = {schedule.n_steps: x.clone()} if schedule.n_steps in keep_steps else {}
    for t in range(schedule.n_steps, 0, -1):
        beta, alpha, alpha_bar = schedule.betas[t - 1], schedule.alphas[t - 1], schedule.alpha_bars[t - 1]
        predicted_noise = model(x, torch.full((n_samples,), t))
        x = (x - beta / (1 - alpha_bar).sqrt() * predicted_noise) / alpha.sqrt()
        if t > 1:
            x = x + beta.sqrt() * torch.randn(x.shape, generator=generator)
        # x is now x_{t-1}
        if t - 1 in keep_steps:
            kept[t - 1] = x.clone()
    return x, kept


def save_figure(figure, figure_name, rect=(0, 0, 1, 1)):
    """Saves and closes a figure. In SVG and PDF files, everything is vector graphics except the point clouds
    (scatter(..., rasterized=True)): thousands of single points would make the file huge and slow to open.

    :param rect: area of the figure used for the plots, (left, bottom, right, top) as fractions
    """
    figure.tight_layout(rect=rect)
    figure.savefig(figure_name, dpi=200)
    plt.close(figure)


def scatter(axis, points, title, color='tab:blue', size=2, alpha=0.5, label=None):
    axis.scatter(points[:, 0], points[:, 1], s=size, color=color, alpha=alpha, linewidths=0, rasterized=True,
                 label=label)
    axis.set_xlim(-PLOT_LIMIT, PLOT_LIMIT)
    axis.set_ylim(-PLOT_LIMIT, PLOT_LIMIT)
    axis.set_aspect('equal')
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, fontsize=9)


def plot_process(schedule, data, kept, steps, figure_name, seed):
    """Top row: forward process data -> noise. Bottom row: sampling noise -> data, at the same steps."""
    generator = torch.Generator().manual_seed(seed)
    figure, axes = plt.subplots(2, len(steps), figsize=(2.6 * len(steps), 5.6))
    for axis, t in zip(axes[0], steps):
        if t == 0:
            points = data
        else:
            noise = torch.randn(data.shape, generator=generator)
            points = schedule.add_noise(data, torch.full((len(data),), t), noise)
        scatter(axis, points, f't = {t}\n(alpha_bar = {1.0 if t == 0 else schedule.alpha_bars[t - 1]:.3f})', color='tab:orange')
    for axis, t in zip(axes[1], reversed(steps)):
        scatter(axis, kept[t], f't = {t}', color='tab:green')
    axes[0, 0].set_ylabel('forward: adding noise')
    axes[1, 0].set_ylabel('sampling: removing noise')
    figure.suptitle('Forward process (top, data -> noise) and sampling (bottom, noise -> data)')
    save_figure(figure, figure_name)


@torch.no_grad()
def plot_trajectories(model, schedule, data, n_paths, figure_name, seed):
    """Paths of single points during sampling, from noise (circle) to the generated point (star)."""
    steps = tuple(range(schedule.n_steps + 1))
    _, kept = sample(model, schedule, n_paths, seed, keep_steps=steps)
    # (T + 1, n_paths, 2), ordered from x_T to x_0
    paths = torch.stack([kept[t] for t in reversed(steps)])
    figure, axis = plt.subplots(figsize=(6, 6))
    for index in range(n_paths):
        line, = axis.plot(paths[:, index, 0], paths[:, index, 1], linewidth=0.7, alpha=0.6)
        axis.plot(*paths[0, index], 'o', color=line.get_color(), markersize=7, markeredgecolor='black', zorder=4)
        axis.plot(*paths[-1, index], '*', color=line.get_color(), markersize=14, markeredgecolor='black', zorder=4)
    # The data on top of the paths, so that the end points can be seen to lie on it
    axis.scatter(data[:, 0], data[:, 1], s=1, color='black', alpha=0.3, linewidths=0, zorder=3, rasterized=True)
    scatter(axis, data[:0], f'{n_paths} sampling trajectories: start (circle) -> end (star), data (black)')
    save_figure(figure, figure_name)


@torch.no_grad()
def plot_x0_predictions(model, schedule, data, steps, figure_name, seed, n_lines=15):
    """Noisy versions x_t of the data (orange) and the model's guess of the clean point x_0 made from them (green).

    Little noise: the guess is close to the right point on the data. Much noise: the noisy point says little
    about where it came from, and the best guess under MSE is an average, close to the mean of all data.

    :param n_lines: for this many points, a line connects the noisy point x_t with its guess x_0
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    points = data[:1000]
    figure, axes = plt.subplots(1, len(steps), figsize=(2.6 * len(steps), 3.4))
    for axis, t in zip(axes, steps):
        t_batch = torch.full((len(points),), t)
        xt = schedule.add_noise(points, t_batch, torch.randn(points.shape, generator=generator))
        predicted_x0 = schedule.predict_x0(xt, t_batch, model(xt, t_batch))
        scatter(axis, data, '', color='grey', size=1, label='data')
        scatter(axis, xt, '', color='tab:orange', size=2, alpha=0.35, label='noisy point x_t (model input)')
        scatter(axis, predicted_x0, f't = {t}', color='tab:green', label='predicted clean point x_0')
        for index in range(n_lines):
            axis.plot(
                (xt[index, 0], predicted_x0[index, 0]), (xt[index, 1], predicted_x0[index, 1]),
                color='black', linewidth=0.6, alpha=0.7,
            )
            axis.plot(*predicted_x0[index], '.', color='black', markersize=3)
    handles, labels = axes[0].get_legend_handles_labels()
    legend = figure.legend(handles, labels, loc='lower center', ncol=3, markerscale=6, frameon=False)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    figure.suptitle(
        f'From noisy point x_t to the predicted clean point x_0 (black lines: {n_lines} examples, dot = x_0)'
    )
    # Room for the legend below the plots
    save_figure(figure, figure_name, rect=(0, 0.08, 1, 1))


def plot_loss(losses, log_every, figure_name):
    figure, axis = plt.subplots(figsize=(6, 3.5))
    axis.plot(losses, linewidth=0.5, alpha=0.3, label='per step')
    window = np.convolve(losses, np.ones(log_every) / log_every, mode='valid')
    axis.plot(np.arange(log_every - 1, len(losses)), window, label=f'mean of {log_every} steps')
    axis.set_xlabel('training step')
    axis.set_ylabel('MSE of the noise prediction')
    axis.legend()
    save_figure(figure, figure_name)


def main(args):
    torch.manual_seed(args.seed)
    # The MLP is so small that the CPU is faster than a GPU
    device = torch.device('mps')
    run_directory, log_file = create_run(args, device)

    data = make_data(args.data, args.n_points, args.seed)
    schedule = NoiseSchedule(args.n_steps, args.beta_start, args.beta_end)
    # Should be close to 0: then x_T is pure noise, and sampling can start from N(0, I)
    log_message(log_file, f'alpha_bar_T = {schedule.alpha_bars[-1]:.2e}')

    model = NoisePredictor(hidden_dim=args.hidden_dim, n_layers=args.n_layers)
    log_message(log_file, f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    losses = train(model, schedule, data, args, log_file)

    T = args.n_steps
    figure_path = lambda name: os.path.join(run_directory, f'{name}.{args.figure_format}')
    steps = (0, T // 10, T // 4, T // 2, T)
    _, kept = sample(model, schedule, args.n_samples, args.seed + 1, keep_steps=steps)
    plot_process(schedule, data[:args.n_samples], kept, steps, figure_path('process'), args.seed)
    plot_trajectories(model, schedule, data, args.n_paths, figure_path('trajectories'), args.seed + 2)
    # Not t = T: there x_0 = (x_T - ...) / sqrt(alpha_bar_T) divides by almost 0 and blows up small errors
    plot_x0_predictions(
        model, schedule, data, (1, T // 20, T // 10, T // 4, T // 2), figure_path('x0_predictions'),
        args.seed + 3,
    )
    plot_loss(losses, args.log_every, figure_path('loss'))
    torch.save({'model': model.state_dict(), 'config': vars(args)}, os.path.join(run_directory, 'model.pt'))
    log_file.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='The smallest possible diffusion model (DDPM), on 2D points')
    parser.add_argument('--data', choices=('spiral', 'gaussians', 'moons'), default='spiral')
    parser.add_argument('--n-points', type=int, default=10000, help='size of the training data set')
    parser.add_argument('--n-steps', type=int, default=200, help='number of diffusion steps T')
    # DDPM uses beta from 1e-4 to 0.02 with T = 1000. With fewer steps, each step must add more noise,
    # so that x_T is still pure noise: the defaults are these values times 1000 / T.
    parser.add_argument('--beta-start', type=float, default=5e-4)
    parser.add_argument('--beta-end', type=float, default=0.1)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--n-layers', type=int, default=3)
    parser.add_argument('--train-steps', type=int, default=10000)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--log-every', type=int, default=500)
    parser.add_argument('--n-samples', type=int, default=2000, help='generated points in process.png')
    parser.add_argument('--n-paths', type=int, default=6, help='trajectories in trajectories.png')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--figure-format', choices=('svg', 'pdf', 'png'), default='svg')
    parser.add_argument('--save-path', type=str, default='out_diffusion_2d')
    main(parser.parse_args())
