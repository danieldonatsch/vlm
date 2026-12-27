"""Runs several trained 2D diffusion models (from diffusion_2d_toy.py) on the exact same starting noise.

One set of random points x_T is drawn once and given to every model. Every model then turns the same points
into its own data (e.g. a spiral or two moons). With DDPM, the fresh noise of every step is the same for all
models too (same seed).

Every point is colored by the direction (angle) of its starting point, and a few starting points are marked
with numbers. This shows where each model takes each starting point:
- DDIM (no fresh noise): the result only depends on the start. Neighboring starts end up next to each other,
  so the colors stay ordered.
- DDPM: the fresh noise of the 200 steps decides as much as the start, so the colors are mixed.

The start does not have to be noise: --start spiral | gaussians | moons uses points of one of the data sets
instead (scaled like the noise, to standard deviation 1), to see what the models make of a start which is
not what they were trained for.

Usage:
    python compare_diffusion_models.py out_diffusion_2d/<spiral run>/model.pt out_diffusion_2d/<moons run>/model.pt
    python compare_diffusion_models.py <spiral model.pt> <moons model.pt> --start spiral
"""
import argparse
import os

import matplotlib.pyplot as plt
import torch

from captioning import create_run
from diffusion_2d_toy import (
    NoisePredictor, NoiseSchedule, describe_sampler, make_data, sample, save_figure, scatter,
)
from my_utils import log_message


def load_model(checkpoint_path, device) -> tuple:
    """Loads a model saved by diffusion_2d_toy.py.

    :return: (tuple) model, its noise schedule, its training data (for the figure), config (dict)
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    model = NoisePredictor(hidden_dim=config['hidden_dim'], n_layers=config['n_layers'])
    model.load_state_dict(checkpoint['model'])
    model.to(device).eval()
    schedule = NoiseSchedule(config['n_steps'], config['beta_start'], config['beta_end'], device=device)
    data = make_data(config['data'], config['n_points'], config['seed'])
    return model, schedule, data, config


def draw_points(axis, points, colors, marked, title, data=None):
    """Points colored by their start, the marked points as numbered circles, and optionally the data in grey."""
    if data is not None:
        scatter(axis, data, '', color='grey', size=1, alpha=0.3)
    axis.scatter(points[:, 0], points[:, 1], s=3, c=colors, linewidths=0, rasterized=True)
    for number, index in enumerate(marked, start=1):
        axis.plot(*points[index], 'o', color=colors[index], markersize=12, markeredgecolor='black')
        axis.annotate(str(number), points[index], ha='center', va='center', fontsize=7, fontweight='bold')
    scatter(axis, points[:0], title)


def main(args):
    device = torch.device(args.device)
    run_directory, log_file = create_run(args, device)

    models = [load_model(path, device) for path in args.checkpoints]
    for path, (_, schedule, _, config) in zip(args.checkpoints, models):
        log_message(log_file, f'{config["data"]:9s} T = {schedule.n_steps}: {path}')

    # The one set of starting points for all models
    generator = torch.Generator().manual_seed(args.seed)
    if args.start == 'noise':
        start = torch.randn((args.n_samples, 2), generator=generator)
    else:
        # Normalized to mean 0 and standard deviation 1 by make_data, the same scale as the noise
        start = make_data(args.start, args.n_samples, args.seed)
    log_message(log_file, f'Starting points: {args.start}')
    # Color = direction of the starting point (hsv is cyclic, so -180 and 180 degrees get the same color)
    angles = torch.atan2(start[:, 1], start[:, 0])
    colors = plt.cm.hsv(((angles + torch.pi) / (2 * torch.pi)).numpy())
    # Starting points to follow, in different directions and at different distances from the center
    marked = torch.randperm(args.n_samples, generator=generator)[:args.n_marked].tolist()

    samplers = [dict(sampler=name, eta=0.0) for name in args.samplers]
    figure, axes = plt.subplots(
        len(samplers), len(models) + 1, figsize=(3.2 * (len(models) + 1), 3.4 * len(samplers)), squeeze=False,
    )
    for row, sampler_args in enumerate(samplers):
        draw_points(axes[row, 0], start, colors, marked, f'start x_T: {args.start}\n(the same for all models)')
        for column, (model, schedule, data, config) in enumerate(models, start=1):
            if sampler_args['sampler'] == 'ddim':
                sampler_args['sampling_steps'] = args.sampling_steps or schedule.n_steps
            points, _ = sample(model, schedule, args.n_samples, args.seed + 1, start=start, **sampler_args)
            name = describe_sampler(**{'sampling_steps': schedule.n_steps, **sampler_args})
            name = f'{config["data"]} model\n{name}' if row == 0 else name
            draw_points(axes[row, column], points, colors, marked, name, data=data)
    figure.suptitle(f'Same start ({args.start}), different models: color = direction of the starting point')
    figure_name = os.path.join(run_directory, f'same_start_{args.start}.{args.figure_format}')
    save_figure(figure, figure_name)
    log_message(log_file, f'Saved {figure_name}')
    log_file.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run several trained 2D diffusion models on the same noise')
    parser.add_argument('checkpoints', nargs='+', help='model.pt files written by diffusion_2d_toy.py')
    parser.add_argument('--samplers', nargs='+', choices=('ddpm', 'ddim'), default=['ddpm', 'ddim'],
                        help='one row per sampler')
    parser.add_argument('--sampling-steps', type=int, default=None, help='DDIM only; default: every step')
    parser.add_argument(
        '--start', choices=('noise', 'spiral', 'gaussians', 'moons'), default='noise',
        help='starting points x_T: random noise, or the points of a data set',
    )
    parser.add_argument('--n-samples', type=int, default=2000, help='number of starting points')
    parser.add_argument('--n-marked', type=int, default=5, help='starting points marked with a number')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--figure-format', choices=('svg', 'pdf', 'png'), default='svg')
    parser.add_argument('--save-path', type=str, default='out_diffusion_2d_compare')
    main(parser.parse_args())
