"""Text to image, step 1: a deterministic decoder which turns a caption into an image.

The caption is encoded by the frozen text encoder of a CLIP checkpoint (see clip.py), or by a new
TextEncoder trained from scratch. The ImageDecoder (vlm_models.py) maps the text embedding to an image,
trained with a pixel loss (MSE or L1) against real images of that caption.

One caption fits many images, because the size and the position of the shape vary. Under MSE, the best
a deterministic model can do is the pixel-wise *mean* of all images of a caption, which is a blurry image.
Under L1 it is the pixel-wise *median*: sharper, but still not one of the real images.
The figures show every generated image next to this mean, this median, and some real samples.

The generated images are judged by the CLIP checkpoint: every image is classified (zero-shot) among all
captions. Color, shape and position accuracies are logged for the training and the held-out combinations.
"""
import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data.colored_shapes as cs
from captioning import create_run
from clip import compute_similarity, encode_texts, load_checkpoint_models, zero_shot_accuracy
from my_utils import get_device, log_message
from vlm_models import ImageDecoder, TextEncoder


SLOT_NAMES = ('color', 'shape', 'position')
PIXEL_LOSSES = {'mse': F.mse_loss, 'l1': F.l1_loss}


def create_text_encoder(args, vocabulary, device) -> tuple:
    """Loads the text encoder (and projection) from the CLIP checkpoint, or creates a new one.

    The CLIP checkpoint is loaded a second time here (the judge has its own copy), so that fine-tuning
    the text encoder with --train-text-encoder does not change the judge.

    :return: (tuple) text encoder, text projection (or None), whether the text encoder is trained
    """
    if args.text_encoder == 'scratch':
        text_encoder = TextEncoder(len(vocabulary), embedding_dim=args.text_dim).to(device)
        return text_encoder, None, True

    (_, text_encoder, _, text_projection), _, _ = load_checkpoint_models(args.clip_checkpoint, args, device)
    if args.text_features == 'encoder':
        text_projection = None
    for module in (text_encoder, text_projection):
        if module is not None:
            module.requires_grad_(args.train_text_encoder)
    return text_encoder, text_projection, args.train_text_encoder


def encode_captions(text_encoder, text_projection, token_ids) -> torch.Tensor:
    """Returns the text features which are fed to the image decoder, shape (B, D)."""
    features = text_encoder(token_ids)
    if text_projection is not None:
        features = text_projection(features)
    return features


def set_train_mode(text_encoder, text_projection, decoder, train, train_text_encoder):
    decoder.train(train)
    for module in (text_encoder, text_projection):
        if module is not None:
            module.train(train and train_text_encoder)


def train_epoch(text_encoder, text_projection, decoder, loader, optimizer, pixel_loss,
                train_text_encoder, device) -> float:
    """Trains the decoder (and the text encoder if train_text_encoder is True) for one epoch.

    :return: (float) mean pixel loss per sample
    """
    set_train_mode(text_encoder, text_projection, decoder, True, train_text_encoder)
    total_loss, n_samples = 0.0, 0
    for images, token_ids in loader:
        images, token_ids = images.to(device), token_ids.to(device)
        with torch.set_grad_enabled(train_text_encoder):
            text_features = encode_captions(text_encoder, text_projection, token_ids)
        loss = pixel_loss(decoder(text_features), images)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        n_samples += images.size(0)
    return total_loss / n_samples


@torch.no_grad()
def evaluate_pixel_loss(text_encoder, text_projection, decoder, loader, pixel_loss, device) -> float:
    """Mean pixel loss between generated images and real images of a data set."""
    set_train_mode(text_encoder, text_projection, decoder, False, False)
    total_loss, n_samples = 0.0, 0
    for images, token_ids in loader:
        images, token_ids = images.to(device), token_ids.to(device)
        generated = decoder(encode_captions(text_encoder, text_projection, token_ids))
        total_loss += pixel_loss(generated, images).item() * images.size(0)
        n_samples += images.size(0)
    return total_loss / n_samples


@torch.no_grad()
def generate_images(text_encoder, text_projection, decoder, captions, vocabulary, device) -> torch.Tensor:
    """Generates one image per caption. The model is deterministic, so one image per caption is all there is.

    :return: (torch.Tensor) images of shape (N, 3, H, W) on the CPU
    """
    set_train_mode(text_encoder, text_projection, decoder, False, False)
    token_ids = torch.stack([cs.tokenize(caption, vocabulary) for caption in captions]).to(device)
    return decoder(encode_captions(text_encoder, text_projection, token_ids)).cpu()


@torch.no_grad()
def judge_images(judge, images, captions, candidate_captions, vocabulary, device) -> dict:
    """Classifies the images with CLIP (zero-shot among candidate_captions) and compares with the captions.

    :param judge: (tuple) image encoder, text encoder, image projection, text projection of a CLIP checkpoint
    :return: (dict) exact-match accuracy, accuracy per word slot (color, shape, position), predicted captions
    """
    image_encoder, text_encoder, image_projection, text_projection = judge
    candidate_embeddings = encode_texts(text_encoder, text_projection, candidate_captions, vocabulary, device)
    image_embeddings = image_projection(image_encoder(images.to(device)))
    best = compute_similarity(image_embeddings, candidate_embeddings).argmax(dim=1).tolist()
    predictions = [candidate_captions[index] for index in best]

    n_slots = len(captions[0].split())
    slot_correct = [0] * n_slots
    for caption, prediction in zip(captions, predictions):
        for slot, (word, predicted_word) in enumerate(zip(caption.split(), prediction.split())):
            slot_correct[slot] += word == predicted_word
    return {
        'accuracy': sum(c == p for c, p in zip(captions, predictions)) / len(captions),
        'slot_accuracy': [count / len(captions) for count in slot_correct],
        'predictions': predictions,
    }


def format_results(name, results, pixel_loss) -> str:
    # Same layout as the captioning logs, so that plot_training_curves.py can read it
    slots = ', '.join(
        f'{slot_name} {accuracy:.1%}' for slot_name, accuracy in zip(SLOT_NAMES, results['slot_accuracy'])
    )
    return f'{name}: exact {results["accuracy"]:.1%}, {slots} | pixel loss {pixel_loss:.4f}'


def real_images(dataset, combination_index) -> torch.Tensor:
    """All images of one combination of a ShapeDataset, shape (samples_per_combination, 3, H, W)."""
    start = combination_index * dataset.samples_per_combination
    return torch.stack([dataset[start + k][0] for k in range(dataset.samples_per_combination)])


def plot_comparison(generated, judge_predictions, dataset, combination_indices, n_real, figure_name, title):
    """Saves a figure with one row per combination: generated image, pixel-wise mean and median of all real
    images of that combination (the optimum under MSE and L1), and n_real real samples.

    :param generated: (torch.Tensor) generated images, one per combination of the dataset
    :param judge_predictions: (list) CLIP predictions for the generated images
    :param dataset: (ShapeDataset) the real images
    :param combination_indices: (list) which combinations of the dataset to show
    """
    n_columns = 3 + n_real
    figure, axes = plt.subplots(
        len(combination_indices), n_columns, figsize=(2 * n_columns, 2.3 * len(combination_indices)), squeeze=False,
    )
    for row_axes, index in zip(axes, combination_indices):
        caption = cs.combination_caption(dataset.combinations[index])
        reals = real_images(dataset, index)
        mse = F.mse_loss(generated[index], reals.mean(dim=0)).item()
        panels = [
            (generated[index], f'{caption}\nCLIP: {judge_predictions[index]}\nMSE to mean: {mse:.4f}'),
            (reals.mean(dim=0), 'pixel mean\n(MSE optimum)'),
            (reals.median(dim=0).values, 'pixel median\n(L1 optimum)'),
        ] + [(reals[k], f'real sample {k + 1}') for k in range(min(n_real, len(reals)))]
        for axis, (image, panel_title) in zip(row_axes, panels):
            axis.imshow(image.permute(1, 2, 0).clamp(0, 1))
            color = 'black'
            if image is generated[index]:
                color = 'green' if judge_predictions[index] == caption else 'red'
            axis.set_title(panel_title, fontsize=8, color=color)
    for axis in axes.ravel():
        axis.axis('off')
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(figure_name)
    plt.close(figure)


def save_checkpoint(run_directory, epoch, decoder, text_encoder, text_projection, optimizer, vocabulary, args) -> str:
    """Saves all model weights and the optimizer state. Returns the checkpoint path."""
    checkpoint_path = os.path.join(run_directory, f'text_to_image_epoch_{epoch:03d}.pt')
    torch.save({
        'epoch': epoch,
        'decoder': decoder.state_dict(),
        'text_encoder': text_encoder.state_dict(),
        'text_projection': None if text_projection is None else text_projection.state_dict(),
        'optimizer': optimizer.state_dict(),
        'vocabulary': vocabulary,
        'config': vars(args),
    }, checkpoint_path)
    return checkpoint_path


def main(args):
    """Train the image decoder (and optionally the text encoder) and evaluate it on held-out combinations."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args)

    # The CLIP checkpoint defines the vocabulary, the image size and whether captions include a position
    judge, vocabulary, clip_config = load_checkpoint_models(args.clip_checkpoint, args, device)
    for module in judge:
        module.requires_grad_(False)
    include_position = getattr(clip_config, 'include_position', False)
    image_size = clip_config.image_size
    all_combinations, train_combinations, held_out_combinations = cs.get_experiment_combinations(include_position)
    all_captions = cs.candidate_captions(all_combinations)
    train_captions = cs.candidate_captions(train_combinations)
    held_out_captions = cs.candidate_captions(held_out_combinations)

    run_directory, log_file = create_run(args, device)
    log_message(log_file, f'- include_position (from CLIP checkpoint): {include_position}')
    log_message(log_file, f'- image_size (from CLIP checkpoint): {image_size}')

    collate_fn = lambda batch: cs.collate_shape_batch(batch, vocabulary)
    train_dataset = cs.ShapeDataset(
        train_combinations, args.samples_per_combination, image_size=image_size, seed=args.seed,
    )
    # Fresh images of the training combinations, to compare against the held-out combinations
    train_eval_dataset = cs.ShapeDataset(
        train_combinations, args.test_samples_per_combination, image_size=image_size, seed=args.seed + 200000,
    )
    test_dataset = cs.ShapeDataset(
        held_out_combinations, args.test_samples_per_combination, image_size=image_size, seed=args.seed + 100000,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    train_eval_loader = DataLoader(train_eval_dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)

    # Sanity check of the judge: how well does it classify *real* held-out images?
    judge_image_encoder, judge_text_encoder, judge_image_projection, judge_text_projection = judge
    judge_accuracy = zero_shot_accuracy(
        judge_image_encoder, judge_image_projection, judge_text_encoder, judge_text_projection,
        test_loader, all_captions, vocabulary, device,
    )
    log_message(log_file, f'CLIP judge accuracy on real held-out images: {judge_accuracy:.1%}')

    text_encoder, text_projection, train_text_encoder = create_text_encoder(args, vocabulary, device)
    with torch.no_grad():
        text_dim = encode_captions(
            text_encoder, text_projection, cs.tokenize(all_captions[0], vocabulary).unsqueeze(0).to(device)
        ).size(1)
    decoder = ImageDecoder(
        text_dim, img_channels=3, img_size=image_size, base_channels=args.base_channels, hidden_dim=args.hidden_dim,
    ).to(device)
    log_message(log_file, f'Text feature dimension: {text_dim}')
    log_message(log_file, f'Decoder parameters: {sum(p.numel() for p in decoder.parameters()):,}')

    parameters = list(decoder.parameters())
    if train_text_encoder:
        for module in (text_encoder, text_projection):
            if module is not None:
                parameters += list(module.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    pixel_loss = PIXEL_LOSSES[args.loss]

    figure_directory = os.path.join(run_directory, 'figures')
    os.makedirs(figure_directory)
    held_out_indices = list(range(len(held_out_combinations)))
    # The same training combinations in every epoch's figure
    train_indices = sorted(random.Random(args.seed).sample(
        range(len(train_combinations)), min(args.visual_examples, len(train_combinations))
    ))

    for epoch in range(args.epochs):
        mean_loss = train_epoch(
            text_encoder, text_projection, decoder, train_loader, optimizer, pixel_loss, train_text_encoder, device,
        )
        train_eval_loss = evaluate_pixel_loss(
            text_encoder, text_projection, decoder, train_eval_loader, pixel_loss, device,
        )
        test_loss = evaluate_pixel_loss(text_encoder, text_projection, decoder, test_loader, pixel_loss, device)
        generated_train = generate_images(text_encoder, text_projection, decoder, train_captions, vocabulary, device)
        generated_test = generate_images(text_encoder, text_projection, decoder, held_out_captions, vocabulary, device)
        train_results = judge_images(judge, generated_train, train_captions, all_captions, vocabulary, device)
        test_results = judge_images(judge, generated_test, held_out_captions, all_captions, vocabulary, device)

        log_message(log_file, f'Epoch {epoch + 1:3d} | Loss: {mean_loss:.4f}')
        log_message(log_file, '    ' + format_results('Train combinations   ', train_results, train_eval_loss))
        log_message(log_file, '    ' + format_results('Held-out combinations', test_results, test_loss))
        save_checkpoint(
            run_directory, epoch + 1, decoder, text_encoder, text_projection, optimizer, vocabulary, args,
        )
        # One figure per epoch and split, to follow the development of the generated images
        for split, generated, results, dataset, indices in (
                ('held_out', generated_test, test_results, test_dataset, held_out_indices),
                ('train', generated_train, train_results, train_eval_dataset, train_indices)):
            plot_comparison(
                generated, results['predictions'], dataset, indices, args.real_examples,
                os.path.join(figure_directory, f'generated_{split}_epoch_{epoch + 1:03d}.png'),
                f'{split.replace("_", "-").capitalize()} combinations ({args.loss.upper()} loss), epoch {epoch + 1}',
            )

    log_message(log_file, 'Held-out captions -> CLIP prediction for the generated image:')
    for caption, prediction in zip(held_out_captions, test_results['predictions']):
        log_message(log_file, f'- {caption} -> {prediction}')
    log_file.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train a deterministic decoder which generates images of colored shapes from captions'
    )
    parser.add_argument(
        '--clip-checkpoint',
        default='out_clip/3w_lr=5e-4_temp=02/vlm_epoch_020.pt',
        help='CLIP checkpoint (from clip.py); its text encoder conditions the decoder (unless --text-encoder '
             'scratch) and its image encoder judges the generated images',
    )
    parser.add_argument(
        '--text-encoder', choices=('clip', 'scratch'), default='clip',
        help='use the CLIP text encoder, or train a new TextEncoder together with the decoder',
    )
    parser.add_argument(
        '--text-features', choices=('projection', 'encoder'), default='projection',
        help='feed the decoder the CLIP text embedding (projection) or the raw text encoder output (encoder)',
    )
    parser.add_argument(
        '--train-text-encoder', action='store_true',
        help='fine-tune the CLIP text encoder instead of keeping it frozen',
    )
    parser.add_argument('--text-dim', type=int, default=64, help='embedding dimension of a new TextEncoder')
    parser.add_argument('--base-channels', type=int, default=128, help='channels of the 4x4 decoder feature map')
    parser.add_argument('--hidden-dim', type=int, default=256, help='width of the decoder MLP')
    parser.add_argument('--loss', choices=tuple(PIXEL_LOSSES), default='mse', help='pixel loss')
    parser.add_argument('--samples-per-combination', type=int, default=500)
    parser.add_argument('--test-samples-per-combination', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--visual-examples', type=int, default=6, help='number of training combinations in generated_train.png',
    )
    parser.add_argument('--real-examples', type=int, default=3, help='real samples shown per combination')
    parser.add_argument('--save-path', type=str, default='out_text_to_image')
    parser.add_argument('--no-gpu', action='store_true')
    main(parser.parse_args())
