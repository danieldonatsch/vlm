"""Unconditional image diffusion (DDPM training) on the colored shapes or on MNIST.

Exactly the algorithm of diffusion_2d_toy.py, with images instead of points and a UNet instead of an MLP:
take a real image x_0, a random step t and Gaussian noise eps, build x_t, and train the UNet to predict eps
(MSE). Sampling (DDPM or DDIM) is in diffusion.py.

Unconditional means: no caption, no label. The model learns all images of the training set and generates
any of them. With --caption "red circle top-left", the training set contains only that one caption, which is the
question from train_text_to_image.py: does diffusion draw sharp circles of different sizes and positions, where
the deterministic decoder drew one blurry average?

Images are scaled to [-1, 1], the same scale as the noise. Two standard tricks make the generated images clean:
- EMA: the figures are made with an exponential moving average of the weights (--ema-decay), which changes
  much more smoothly than the weights themselves. Early in training the weights jump from step to step,
  and every jump changes the generated images.
- Clipping: in every sampling step, the guessed clean image is clipped to [-1, 1] (see diffusion.py).

One epoch is len(images) / batch_size training steps: only 79 for 10000 shapes. The log shows the total.

Output (in the run directory):
- real_images.png: training images, for comparison
- figures/samples_epoch_NNN.png: generated images after every epoch, always from the same starting noise
- process.png: forward process on real images (top) and sampling (bottom), at several steps t
- log.txt: loss per epoch; for the shapes also how clean and how varied the generated images are
  (off-palette pixels, size and position of the shape), next to the same numbers for real images
- model_epoch_NNN.pt: checkpoints (model, EMA model, optimizer); continue with --checkpoint <run>/model_epoch_NNN.pt

Usage:
    python train_diffusion_images.py --caption "red circle top-left"      # one caption
    python train_diffusion_images.py                                      # all shapes
    python train_diffusion_images.py --dataset mnist
"""
import argparse
import copy
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import ImageColor
from torchvision.datasets import MNIST

import data.colored_shapes as cs
from captioning import create_run
from diffusion import NoiseSchedule, describe_sampler, sample
from my_utils import get_device, log_message
from vlm_models import UNet


# Settings a loaded model was built and trained for: they always come from the checkpoint
FIXED_SETTINGS = (
    'dataset', 'caption', 'include_position', 'image_size', 'n_images',
    'base_channels', 'channel_multipliers', 'n_blocks', 'attention', 'n_steps', 'beta_start', 'beta_end',
)
# Value of settings added later, for checkpoints saved before they existed
OLD_CHECKPOINT_DEFAULTS = {'attention': False}
# Settings taken from the checkpoint too, unless they are given on the command line
DEFAULT_SETTINGS = ('batch_size', 'lr', 'dropout', 'ema_decay', 'seed')
# Images never leave [-1, 1]: the guessed clean image is clipped to this range during sampling
CLIP_RANGE = (-1, 1)

# An image is "mixed" if its second most frequent shape color covers at least this fraction of the shape
MIXED_THRESHOLD = 0.1
# The colors of the shapes data set plus the white background, as RGB in [0, 1]
PALETTE = torch.tensor([ImageColor.getrgb(color) for color in ('white',) + cs.COLORS], dtype=torch.float32) / 255


def load_images(args) -> tuple:
    """Returns the training images as one tensor (N, C, H, W) with values in [-1, 1], and a description."""
    if args.dataset == 'mnist':
        dataset = MNIST(root='../data', train=True, download=True)
        images = dataset.data[:args.n_images].float().unsqueeze(1) / 255
        return images * 2 - 1, f'MNIST, {len(images)} images'

    if args.caption is not None:
        combination = tuple(args.caption.split())
        vocabulary = (cs.COLORS, cs.SHAPES, cs.POSITIONS)
        if not 2 <= len(combination) <= 3 or any(w not in v for w, v in zip(combination, vocabulary)):
            raise ValueError(f'--caption must be "color shape [position]", e.g. "red circle top-left": {args.caption}')
        combinations = [combination]
    else:
        combinations, _, _ = cs.get_experiment_combinations(args.include_position)
    per_combination = max(args.n_images // len(combinations), 1)
    dataset = cs.ShapeDataset(combinations, per_combination, image_size=args.image_size, seed=args.seed)
    images = torch.stack([dataset[index][0] for index in range(len(dataset))])
    return images * 2 - 1, f'shapes, {len(combinations)} caption(s), {len(images)} images'


def save_image_grid(images, path, n_columns=8, scale=4):
    """Saves images (values in [-1, 1]) as one PNG grid, enlarged by scale (nearest neighbor, no smoothing)."""
    images = (images.clamp(-1, 1) + 1) / 2
    grid = torchvision.utils.make_grid(images, nrow=n_columns, padding=1, pad_value=0.5)
    grid = F.interpolate(grid.unsqueeze(0), scale_factor=scale, mode='nearest')[0]
    torchvision.utils.save_image(grid, path)


def shape_statistics(images) -> dict:
    """How clean and how varied images of the shapes data set are.

    - off_palette: fraction of pixels which are neither white nor one of the five colors. Real images have
      none (the shapes are drawn without anti-aliasing); blurry or noisy images have many.
    - area, x, y: size of the shape (fraction of the image) and its center (0 = left/top, 1 = right/bottom).
      Their standard deviations show the variety: a model drawing always the same shape has std 0.
    - mixed: fraction of images whose shape has two colors (e.g. half blue, half green). Every shape pixel is
      assigned to the nearest of the five colors; an image counts as mixed if its second most frequent color
      covers at least MIXED_THRESHOLD of the shape. Off-palette cannot see this: both halves are palette colors.

    :param images: (torch.Tensor) images (N, 3, H, W) with values in [-1, 1]
    :return: (dict) off_palette, and (mean, std) for area, x and y
    """
    images = ((images.clamp(-1, 1) + 1) / 2).cpu()
    pixels = images.permute(0, 2, 3, 1).reshape(-1, 3)
    distance = (pixels[:, None, :] - PALETTE[None]).abs().amax(dim=2).amin(dim=1)
    # Every color has a channel at 0, white has none: a pixel belongs to the shape if a channel is clearly below 1
    mask = (images.amin(dim=1) < 0.75).float()
    size = images.shape[-1]
    coordinates = (torch.arange(size, dtype=torch.float32) + 0.5) / size
    n_pixels = mask.sum(dim=(1, 2)).clamp_min(1)
    statistics = {
        'area': mask.mean(dim=(1, 2)),
        'x': (mask * coordinates[None, None, :]).sum(dim=(1, 2)) / n_pixels,
        'y': (mask * coordinates[None, :, None]).sum(dim=(1, 2)) / n_pixels,
    }
    result = {name: (values.mean().item(), values.std().item()) for name, values in statistics.items()}
    result['off_palette'] = (distance > 0.25).float().mean().item()
    # Two-color shapes: count the shape pixels of every color (white, PALETTE[0], is left out)
    nearest_color = (pixels[:, None, :] - PALETTE[None, 1:]).abs().amax(dim=2).argmin(dim=1).view(mask.shape)
    color_counts = torch.stack([((nearest_color == c) * mask).sum(dim=(1, 2)) for c in range(len(PALETTE) - 1)], 1)
    second_color = color_counts.sort(dim=1, descending=True).values[:, 1]
    is_mixed = second_color >= MIXED_THRESHOLD * color_counts.sum(dim=1).clamp_min(1)
    result['mixed'] = (is_mixed.sum().item(), len(images))
    return result


def format_statistics(name, statistics) -> str:
    # The "%" values are picked up by plot_training_curves.py
    n_mixed, n_images = statistics['mixed']
    return (
        f'{name}: off-palette pixels {statistics["off_palette"]:.1%}, '
        f'mixed colors {n_mixed / n_images:.1%} ({n_mixed}/{n_images}) | '
        + ', '.join(f'{key} {statistics[key][0]:.3f} ± {statistics[key][1]:.3f}' for key in ('area', 'x', 'y'))
    )


def train_epoch(model, ema_model, optimizer, schedule, images, args, steps_done) -> tuple:
    """One pass over all training images. Returns the mean loss and the total number of training steps."""
    model.train()
    batch_size = args.batch_size
    device = images.device
    order = torch.randperm(len(images), device=device)
    total_loss, n_batches = torch.zeros((), device=device), 0
    for start in range(0, len(images), batch_size):
        x0 = images[order[start:start + batch_size]]
        # Every image gets its own random step t and its own noise
        t = torch.randint(1, schedule.n_steps + 1, (len(x0),), device=device)
        noise = torch.randn_like(x0)
        loss = F.mse_loss(model(schedule.add_noise(x0, t, noise), t), noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        steps_done += 1
        update_ema(ema_model, model, args.ema_decay, steps_done)
        # Summed on the device: .item() in every step would wait for the GPU each time
        total_loss += loss.detach()
        n_batches += 1
    return (total_loss / n_batches).item(), steps_done


@torch.no_grad()
def update_ema(ema_model, model, decay, step):
    """ema = decay * ema + (1 - decay) * weights. With decay 0.999 it averages over roughly the last 1000 steps.

    In the first steps the decay is smaller, so that the EMA does not keep the random initial weights for long.
    """
    decay = min(decay, (1 + step) / (10 + step))
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
        ema_parameter.lerp_(parameter, 1 - decay)


def plot_process(model, schedule, images, sampler_args, figure_name, seed, n_images=4):
    """Top: forward process on real images. Bottom: sampling of new images. Columns: the same steps t."""
    T = schedule.n_steps
    steps = (0, T // 10, T // 4, T // 2, 3 * T // 4, T)
    generator = torch.Generator().manual_seed(seed)
    real = images[:n_images]
    noise = torch.randn(real.shape, generator=generator).to(real.device)
    forward = [real if t == 0 else schedule.add_noise(real, torch.full((n_images,), t, device=real.device), noise)
               for t in steps]
    _, kept = sample(model, schedule, n_images, seed, sample_shape=tuple(images.shape[1:]), keep_steps=steps,
                     clip_range=CLIP_RANGE, **sampler_args)
    backward = [kept[max(k for k in kept if k <= t)] for t in reversed(steps)]

    figure, axes = plt.subplots(2 * n_images, len(steps), figsize=(1.6 * len(steps), 1.7 * 2 * n_images))
    for row in range(2 * n_images):
        columns = forward if row < n_images else backward
        column_steps = steps if row < n_images else tuple(reversed(steps))
        for column, (batch, t) in enumerate(zip(columns, column_steps)):
            image = (batch[row % n_images].cpu().clamp(-1, 1) + 1) / 2
            axis = axes[row, column]
            axis.imshow(image.permute(1, 2, 0).squeeze(-1), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            axis.set_xticks([])
            axis.set_yticks([])
            if row in (0, n_images):
                axis.set_title(f't = {t}', fontsize=9)
    axes[0, 0].set_ylabel('forward', fontsize=9)
    axes[n_images, 0].set_ylabel('sampling', fontsize=9)
    figure.suptitle(f'Forward process on real images (top) and sampling (bottom, {describe_sampler(**sampler_args)})')
    figure.tight_layout()
    figure.savefig(figure_name, dpi=150)
    plt.close(figure)


def save_checkpoint(run_directory, epoch, steps_done, model, ema_model, optimizer, losses, args) -> str:
    path = os.path.join(run_directory, f'model_epoch_{epoch:03d}.pt')
    torch.save({
        'epoch': epoch, 'steps_done': steps_done, 'model': model.state_dict(), 'ema': ema_model.state_dict(),
        'optimizer': optimizer.state_dict(), 'losses': losses, 'config': vars(args),
    }, path)
    return path


def main(args, checkpoint=None):
    torch.manual_seed(args.seed)
    device = get_device(args)
    run_directory, log_file = create_run(args, device)
    figure_directory = os.path.join(run_directory, 'figures')
    os.makedirs(figure_directory)

    images, description = load_images(args)
    images = images.to(device)
    image_shape = tuple(images.shape[1:])
    log_message(log_file, f'Training data: {description}, shape {image_shape}')
    save_image_grid(images[:64], os.path.join(run_directory, 'real_images.png'))
    is_shapes = args.dataset == 'shapes'
    if is_shapes:
        log_message(log_file, format_statistics('Real images     ', shape_statistics(images[:args.n_eval])))

    schedule = NoiseSchedule(args.n_steps, args.beta_start, args.beta_end, device=device)
    log_message(log_file, f'alpha_bar_T = {schedule.alpha_bars[-1]:.2e}')
    model = UNet(
        img_channels=image_shape[0], base_channels=args.base_channels,
        channel_multipliers=tuple(args.channel_multipliers), n_blocks=args.n_blocks, dropout=args.dropout,
        attention=args.attention,
    ).to(device)
    log_message(log_file, f'UNet parameters: {sum(p.numel() for p in model.parameters()):,}')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    epochs_done, steps_done, losses = 0, 0, []
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = args.lr
        epochs_done, losses = checkpoint['epoch'], checkpoint['losses']
        steps_done = checkpoint.get('steps_done', epochs_done * -(-len(images) // args.batch_size))
        log_message(log_file, f'Loaded model after {epochs_done} epochs ({steps_done} steps): {args.checkpoint}')
    # The smoothed copy of the model, used for all figures
    ema_model = copy.deepcopy(model).requires_grad_(False)
    if checkpoint is not None and 'ema' in checkpoint:
        ema_model.load_state_dict(checkpoint['ema'])

    sampler_args = dict(
        sampler=args.sampler, eta=args.eta,
        sampling_steps=args.sampling_steps if args.sampler == 'ddim' else args.n_steps,
    )
    log_message(log_file, f'Sampler for the figures: {describe_sampler(**sampler_args)}')
    if sampler_args['sampler'] == 'ddpm':
        sampler_args['sampling_steps'] = None

    for epoch in range(epochs_done + 1, epochs_done + args.epochs + 1):
        start_time = time.time()
        # Different random batches, steps and noise in every epoch, also after loading a checkpoint
        torch.manual_seed(args.seed + epoch)
        loss, steps_done = train_epoch(model, ema_model, optimizer, schedule, images, args, steps_done)
        train_time = time.time() - start_time
        losses.append(loss)

        # Always the same starting noise (same seed), so the figures show how the model develops
        generated, _ = sample(ema_model, schedule, args.n_eval, args.seed + 1, sample_shape=image_shape,
                              keep_steps=(), clip_range=CLIP_RANGE, **sampler_args)
        save_image_grid(generated[:64], os.path.join(figure_directory, f'samples_epoch_{epoch:03d}.png'))
        log_message(log_file, f'Epoch {epoch:3d} | Loss: {loss:.4f} | {steps_done} steps | training {train_time:.0f} s, '
                              f'sampling {time.time() - start_time - train_time:.0f} s')
        if is_shapes:
            log_message(log_file, '    ' + format_statistics('Generated images', shape_statistics(generated)))
        save_checkpoint(run_directory, epoch, steps_done, model, ema_model, optimizer, losses, args)

    plot_process(ema_model, schedule, images, sampler_args, os.path.join(run_directory, 'process.png'), args.seed + 2)
    log_file.close()


def create_parser():
    parser = argparse.ArgumentParser(description='Unconditional image diffusion on colored shapes or MNIST')
    parser.add_argument('--checkpoint', default=None,
                        help='model_epoch_NNN.pt of an earlier run: continue its training for --epochs more epochs')
    parser.add_argument('--dataset', choices=('shapes', 'mnist'), default='shapes')
    parser.add_argument('--caption', default=None,
                        help='shapes only: train on this one caption, e.g. "red circle top-left"; default: all')
    parser.add_argument('--include-position', action='store_true',
                        help='shapes without --caption: all captions with position')
    parser.add_argument('--image-size', type=int, default=32, help='shapes only; MNIST is always 28')
    parser.add_argument('--n-images', type=int, default=None,
                        help='number of training images; default: 10000 shapes, 60000 MNIST')
    parser.add_argument('--base-channels', type=int, default=32)
    parser.add_argument('--channel-multipliers', type=int, nargs='+', default=[1, 2, 2])
    parser.add_argument('--n-blocks', type=int, default=2, help='residual blocks per level')
    parser.add_argument('--attention', action='store_true',
                        help='self-attention at the lowest resolution (between the two middle blocks)')
    parser.add_argument('--dropout', type=float, default=0.0)
    # The values of the DDPM paper
    parser.add_argument('--n-steps', type=int, default=1000, help='number of diffusion steps T')
    parser.add_argument('--beta-start', type=float, default=1e-4)
    parser.add_argument('--beta-end', type=float, default=0.02)
    parser.add_argument('--epochs', type=int, default=20, help='with --checkpoint: number of additional epochs')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--ema-decay', type=float, default=0.999,
                        help='decay of the moving average of the weights used for the figures')
    parser.add_argument('--sampler', choices=('ddpm', 'ddim'), default='ddim',
                        help='sampler for the figures; DDIM with few steps is much faster')
    parser.add_argument('--sampling-steps', type=int, default=100, help='DDIM only')
    parser.add_argument('--eta', type=float, default=0.0, help='DDIM only: amount of fresh noise')
    parser.add_argument('--n-eval', type=int, default=128,
                        help='images generated after every epoch (64 of them in the figure)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-path', type=str, default='out_diffusion_images')
    parser.add_argument('--no-gpu', action='store_true')
    return parser


def parse_args():
    """Parses the command line. With --checkpoint, the settings of the loaded model replace the defaults."""
    parser = create_parser()
    args = parser.parse_args()
    checkpoint = None
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        config = {**OLD_CHECKPOINT_DEFAULTS, **checkpoint['config']}
        parser.set_defaults(**{name: config[name] for name in FIXED_SETTINGS + DEFAULT_SETTINGS})
        # Parse again: now only values given on the command line can differ from the checkpoint
        args = parser.parse_args()
        for name in FIXED_SETTINGS:
            if getattr(args, name) != config[name]:
                parser.error(f'--{name.replace("_", "-")} cannot be changed, the checkpoint uses {config[name]}')
    if args.n_images is None:
        args.n_images = 60000 if args.dataset == 'mnist' else 10000
    if args.dataset == 'mnist' and args.caption is not None:
        parser.error('--caption only works with --dataset shapes')
    if args.sampler == 'ddim' and not 1 <= args.sampling_steps <= args.n_steps:
        parser.error(f'--sampling-steps must be between 1 and --n-steps ({args.n_steps})')
    return args, checkpoint


if __name__ == '__main__':
    main(*parse_args())
