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

Sampling: start with pure noise x_T ~ N(0, I) and go backwards. Both samplers use the same trained model.

DDPM (--sampler ddpm), every step t = T, ..., 1:
    x_{t-1} = (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_model(x_t, t)) / sqrt(alpha_t) + sqrt(beta_t) * z
with fresh noise z ~ N(0, I) in every step (z = 0 in the last step).

DDIM (--sampler ddim): guess the clean point and the noise, and mix them again with the closed form,
at a lower noise level s < t (s = t - 1, or larger jumps with --sampling-steps):
    x0_guess = (x_t - sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_bar_t),      eps = eps_model(x_t, t)
    x_s = sqrt(alpha_bar_s) * x0_guess + sqrt(1 - alpha_bar_s - sigma^2) * eps + sigma * z
With --eta 0 (sigma = 0) no fresh noise is added: the same start always gives the same result.
--eta 1 adds about as much fresh noise as DDPM.

Figures (in the run directory, as SVG by default, see --figure-format):
- process: top row the forward process (data -> noise), bottom row sampling (noise -> data)
- trajectories: the paths of some individual points during sampling
- samplers: the generated points of DDPM, DDPM without fresh noise, and DDIM with 200, 20 and 5 steps,
  all from the same starting noise
- x0_predictions: noisy points x_t and the model's guess of the clean point x_0 made from them.
  At high noise the guesses move towards the mean of the data: the same averaging as in train_text_to_image.py.
- loss: training loss

A trained model can be loaded with --checkpoint <run>/model.pt, to continue the training for --train-steps
more steps, or with --train-steps 0 to only make the figures.

All tensors live on --device (cpu, mps or cuda). Random numbers are drawn on the CPU and then moved there,
so a seed gives the same noise on every device.
"""
import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from captioning import create_run
from diffusion import (
    NoiseSchedule, describe_sampler, sample, sinusoidal_embedding,
)
from my_utils import log_message


# Settings a loaded model was built and trained for: they always come from the checkpoint
FIXED_SETTINGS = ('n_steps', 'beta_start', 'beta_end', 'hidden_dim', 'n_layers')
# Settings taken from the checkpoint too, unless they are given on the command line
DEFAULT_SETTINGS = ('data', 'n_points', 'batch_size', 'lr', 'seed')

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


def train(model, optimizer, schedule, data, args, log_file, steps_done=0) -> list:
    """Trains the noise predictor for args.train_steps steps. Returns the loss of every training step.

    :param steps_done: (int) number of training steps the model already had (0 for a new model)
    """
    # A continued training must not repeat the random points, steps t and noise of the first training
    generator = torch.Generator().manual_seed(args.seed + steps_done)
    device = data.device
    losses = []
    model.train()
    for step in range(steps_done + 1, steps_done + args.train_steps + 1):
        # Random numbers on the CPU (reproducible on every device), then moved to the device
        x0 = data[torch.randint(len(data), (args.batch_size,), generator=generator).to(device)]
        # Every point gets its own random step t and its own noise
        t = torch.randint(1, schedule.n_steps + 1, (args.batch_size,), generator=generator).to(device)
        noise = torch.randn(x0.shape, generator=generator).to(device)
        xt = schedule.add_noise(x0, t, noise)
        loss = F.mse_loss(model(xt, t), noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % args.log_every == 0:
            log_message(log_file, f'Step {step:6d} | Loss: {np.mean(losses[-args.log_every:]):.4f}')
    return losses


def save_figure(figure, figure_name, rect=(0, 0, 1, 1)):
    """Saves and closes a figure. In SVG and PDF files, everything is vector graphics except the point clouds
    (scatter(..., rasterized=True)): thousands of single points would make the file huge and slow to open.

    :param rect: area of the figure used for the plots, (left, bottom, right, top) as fractions
    """
    figure.tight_layout(rect=rect)
    figure.savefig(figure_name, dpi=200)
    plt.close(figure)


def scatter(axis, points, title, color='tab:blue', size=2, alpha=0.5, label=None):
    points = points.cpu()
    axis.scatter(points[:, 0], points[:, 1], s=size, color=color, alpha=alpha, linewidths=0, rasterized=True,
                 label=label)
    axis.set_xlim(-PLOT_LIMIT, PLOT_LIMIT)
    axis.set_ylim(-PLOT_LIMIT, PLOT_LIMIT)
    axis.set_aspect('equal')
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, fontsize=9)


def plot_process(schedule, data, kept, steps, sampler_name, figure_name, seed):
    """Top row: forward process data -> noise. Bottom row: sampling noise -> data, at the same steps.

    :param kept: (dict) t -> x_t from sample(). If a step was skipped (DDIM with few steps), the closest
        visited step is shown.
    """
    generator = torch.Generator().manual_seed(seed)
    figure, axes = plt.subplots(2, len(steps), figsize=(2.6 * len(steps), 5.6))
    for axis, t in zip(axes[0], steps):
        if t == 0:
            points = data
        else:
            noise = torch.randn(data.shape, generator=generator).to(data.device)
            points = schedule.add_noise(data, torch.full((len(data),), t, device=data.device), noise)
        scatter(axis, points, f't = {t}\n(alpha_bar = {1.0 if t == 0 else schedule.alpha_bars[t - 1]:.3f})', color='tab:orange')
    for axis, t in zip(axes[1], reversed(steps)):
        visited = min(kept, key=lambda visited_t: abs(visited_t - t))
        scatter(axis, kept[visited], f't = {visited}', color='tab:green')
    axes[0, 0].set_ylabel('forward: adding noise')
    axes[1, 0].set_ylabel('sampling: removing noise')
    figure.suptitle(f'Forward process (top, data -> noise) and sampling (bottom, noise -> data, {sampler_name})')
    save_figure(figure, figure_name)


@torch.no_grad()
def plot_trajectories(model, schedule, data, n_paths, sampler_args, figure_name, seed):
    """Paths of single points during sampling, from noise (circle) to the generated point (star).

    :param sampler_args: (dict) sampler, sampling_steps, eta, as for sample()
    """
    figure, axis = plt.subplots(figsize=(6, 6))
    draw_trajectories(axis, model, schedule, data, n_paths, sampler_args, seed)
    scatter(axis, data[:0], f'{n_paths} sampling trajectories ({describe_sampler(**sampler_args)}):\n'
                            'start (circle) -> end (star), data (black)')
    save_figure(figure, figure_name)


def draw_trajectories(axis, model, schedule, data, n_paths, sampler_args, seed, data_alpha=0.3):
    _, kept = sample(model, schedule, n_paths, seed, **sampler_args)
    # (number of visited steps, n_paths, 2), ordered from x_T to x_0
    paths = torch.stack([kept[t] for t in sorted(kept, reverse=True)])
    for index in range(n_paths):
        line, = axis.plot(paths[:, index, 0], paths[:, index, 1], '.-', linewidth=0.7, alpha=0.6)
        axis.plot(*paths[0, index], 'o', color=line.get_color(), markersize=7, markeredgecolor='black', zorder=4)
        axis.plot(*paths[-1, index], '*', color=line.get_color(), markersize=14, markeredgecolor='black', zorder=4)
    # The data on top of the paths, so that the end points can be seen to lie on it
    data = data.cpu()
    axis.scatter(data[:, 0], data[:, 1], s=1, color='black', alpha=data_alpha, linewidths=0, zorder=3,
                 rasterized=True)


@torch.no_grad()
def plot_sampler_comparison(model, schedule, data, n_samples, n_paths, figure_name, seed):
    """One column per sampler, all from the same starting noise: generated points (top), some paths (bottom)."""
    T = schedule.n_steps
    configurations = [
        dict(sampler='ddpm'),
        dict(sampler='ddpm', fresh_noise=False),
    ] + [dict(sampler='ddim', sampling_steps=steps, eta=0.0) for steps in sorted({T, max(T // 10, 1), min(5, T)},
                                                                                  reverse=True)]
    figure, axes = plt.subplots(2, len(configurations), figsize=(2.8 * len(configurations), 6), squeeze=False)
    for column, configuration in enumerate(configurations):
        name = describe_sampler(**{'sampling_steps': T, 'eta': 0.0, **configuration})
        points, _ = sample(model, schedule, n_samples, seed, **configuration)
        scatter(axes[0, column], data, '', color='grey', size=1)
        scatter(axes[0, column], points, name, color='tab:green')
        draw_trajectories(axes[1, column], model, schedule, data, n_paths, configuration, seed, data_alpha=0.1)
        scatter(axes[1, column], data[:0], f'{n_paths} paths')
    figure.suptitle('Generated points (top, green) and paths (bottom) of different samplers, same starting noise')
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
    device = data.device
    figure, axes = plt.subplots(1, len(steps), figsize=(2.6 * len(steps), 3.4))
    for axis, t in zip(axes, steps):
        t_batch = torch.full((len(points),), t, device=device)
        xt = schedule.add_noise(points, t_batch, torch.randn(points.shape, generator=generator).to(device))
        predicted_x0 = schedule.predict_x0(xt, t_batch, model(xt, t_batch))
        xt, predicted_x0 = xt.cpu(), predicted_x0.cpu()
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


def plot_loss(losses, log_every, figure_name, first_step=1):
    """:param first_step: (int) training step of losses[0]; > 1 if the earlier losses are not known"""
    figure, axis = plt.subplots(figsize=(6, 3.5))
    steps = np.arange(first_step, first_step + len(losses))
    axis.plot(steps, losses, linewidth=0.5, alpha=0.3, label='per step')
    window = min(log_every, len(losses))
    axis.plot(steps[window - 1:], np.convolve(losses, np.ones(window) / window, mode='valid'),
              label=f'mean of {window} steps')
    axis.set_xlabel('training step')
    axis.set_ylabel('MSE of the noise prediction')
    axis.legend()
    save_figure(figure, figure_name)


def parse_args():
    """Parses the command line. With --checkpoint, the settings of the loaded model replace the defaults.

    :return: (tuple) arguments, checkpoint (dict, or None for a new model)
    """
    parser = create_parser()
    args = parser.parse_args()
    if args.train_steps < 0:
        parser.error('--train-steps must not be negative')
    if args.sampling_steps is not None and args.sampler == 'ddpm':
        parser.error('--sampling-steps needs --sampler ddim: DDPM must visit every step')
    if args.checkpoint is None:
        if args.train_steps == 0:
            parser.error('--train-steps 0 needs a trained model, see --checkpoint')
        check_sampling_steps(parser, args)
        return args, None

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    parser.set_defaults(**{name: config[name] for name in FIXED_SETTINGS + DEFAULT_SETTINGS})
    # Parse again: now only values given on the command line can differ from the checkpoint
    args = parser.parse_args()
    for name in FIXED_SETTINGS:
        if getattr(args, name) != config[name]:
            parser.error(f'--{name.replace("_", "-")} cannot be changed, the checkpoint uses {config[name]}')
    check_sampling_steps(parser, args)
    return args, checkpoint


def check_sampling_steps(parser, args):
    if args.sampling_steps is not None and not 1 <= args.sampling_steps <= args.n_steps:
        parser.error(f'--sampling-steps must be between 1 and --n-steps ({args.n_steps})')


def main(args, checkpoint=None):
    start_time = time.time()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run_directory, log_file = create_run(args, device)

    data = make_data(args.data, args.n_points, args.seed).to(device)
    schedule = NoiseSchedule(args.n_steps, args.beta_start, args.beta_end, device=device)
    # Should be close to 0: then x_T is pure noise, and sampling can start from N(0, I)
    log_message(log_file, f'alpha_bar_T = {schedule.alpha_bars[-1]:.2e}')

    model = NoisePredictor(hidden_dim=args.hidden_dim, n_layers=args.n_layers).to(device)
    log_message(log_file, f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_done, losses = 0, []
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
        # Older checkpoints contain only the model and the config
        steps_done = checkpoint.get('steps_done', checkpoint['config']['train_steps'])
        losses = checkpoint.get('losses', [])
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            # The optimizer state contains the old learning rate; --lr has priority
            for group in optimizer.param_groups:
                group['lr'] = args.lr
        log_message(log_file, f'Loaded model after {steps_done} training steps: {args.checkpoint}')

    if args.train_steps > 0:
        losses = losses + train(model, optimizer, schedule, data, args, log_file, steps_done)
        steps_done += args.train_steps
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'steps_done': steps_done,
            'losses': losses,
            'config': vars(args),
        }, os.path.join(run_directory, 'model.pt'))

    T = args.n_steps
    figure_path = lambda name: os.path.join(run_directory, f'{name}.{args.figure_format}')
    steps = (0, T // 20, T // 10, T // 4, T)
    #steps = (0, 150, 175, 190, 200)
    sampler_args = dict(sampler=args.sampler, sampling_steps=args.sampling_steps or T, eta=args.eta)
    sampler_name = describe_sampler(**sampler_args)
    log_message(log_file, f'Sampler: {sampler_name}')
    _, kept = sample(model, schedule, args.n_samples, args.seed + 1, **sampler_args)
    plot_process(schedule, data[:args.n_samples], kept, steps, sampler_name, figure_path('process'), args.seed)
    plot_trajectories(model, schedule, data, args.n_paths, sampler_args, figure_path('trajectories'), args.seed + 2)
    plot_sampler_comparison(
        model, schedule, data, args.n_samples, min(args.n_paths, 3), figure_path('samplers'), args.seed + 1,
    )
    # Not t = T: there x_0 = (x_T - ...) / sqrt(alpha_bar_T) divides by almost 0 and blows up small errors
    plot_x0_predictions(
        model, schedule, data, (1, T // 20, T // 10, T // 4, T // 2), figure_path('x0_predictions'),
        args.seed + 3,
    )
    if losses:
        plot_loss(losses, args.log_every, figure_path('loss'), first_step=steps_done - len(losses) + 1)
    log_message(log_file, f'Runtime: {time.time() - start_time} sec')
    log_file.close()


def create_parser():
    parser = argparse.ArgumentParser(description='The smallest possible diffusion model (DDPM), on 2D points')
    parser.add_argument(
        '--checkpoint', default=None,
        help='model.pt of an earlier run: continue its training, or only make the figures with --train-steps 0',
    )
    parser.add_argument('--data', choices=('spiral', 'gaussians', 'moons'), default='spiral')
    parser.add_argument('--n-points', type=int, default=10000, help='size of the training data set')
    parser.add_argument('--n-steps', type=int, default=200, help='number of diffusion steps T')
    # DDPM uses beta from 1e-4 to 0.02 with T = 1000. With fewer steps, each step must add more noise,
    # so that x_T is still pure noise: the defaults are these values times 1000 / T.
    parser.add_argument('--beta-start', type=float, default=5e-4)
    parser.add_argument('--beta-end', type=float, default=0.1)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--n-layers', type=int, default=3)
    parser.add_argument(
        '--train-steps', type=int, default=10000,
        help='number of training steps; with --checkpoint, the number of additional steps (0: no training)',
    )
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--log-every', type=int, default=500)
    parser.add_argument(
        '--sampler', choices=('ddpm', 'ddim'), default='ddpm', help='sampler for the process and trajectories figures',
    )
    parser.add_argument(
        '--sampling-steps', type=int, default=None,
        help='DDIM only: number of sampling steps (model calls), at most --n-steps; default: --n-steps',
    )
    parser.add_argument(
        '--eta', type=float, default=0.0, help='DDIM only: fresh noise, 0 (none, deterministic) ... 1 (like DDPM)',
    )
    parser.add_argument('--n-samples', type=int, default=2000, help='generated points in process.png')
    parser.add_argument('--n-paths', type=int, default=6, help='trajectories in trajectories.png')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--device', choices=('cpu', 'mps', 'cuda'), default='cpu',
        help='the MLP is so small that the CPU can be faster than a GPU',
    )
    parser.add_argument('--figure-format', choices=('svg', 'pdf', 'png'), default='svg')
    parser.add_argument('--save-path', type=str, default='out_diffusion_2d')
    return parser


if __name__ == '__main__':
    main(*parse_args())
