# VLM
Some Vision-Language (Model) Experiments


## CLIP

In `clip.py` is a very small example of a clip-style model.
The goal is to find a common feature space between a vision and a language encoder.
We train a total of four models at the same time: 
Vision encoder (CNN), language encoder (the mean of the embeddings) and two linear projections.
The loss is built such, that the encoded text and the encoded image of corresponding text-image pairs are similar vectors. 

## Image captioning

`train_captioner.py` trains a small decoder-only transformer (`CaptionDecoder` in `vlm_models.py`)
that generates captions such as "red circle".
The image embedding is projected to one "visual token" in front of the caption tokens,
and the decoder learns to predict the next word (teacher forcing, cross-entropy).
At test time, captions are generated greedily, word by word, until `<eos>`.

```
# Use the frozen image encoder of a trained CLIP checkpoint
python train_captioner.py --checkpoint-path out_clip/<run>/clip_epoch_020.pt
# Train image encoder and decoder from scratch
python train_captioner.py
```

## Captioning images with two shapes

`train_multi_captioner.py` captions 128 px images with two shapes, e.g. "red circle left of green square"
(data set in `data/multi_shapes.py`).
Instead of one image vector, the `SpatialImageEncoder` returns a grid of visual tokens (default 4x4),
which are all put in front of the caption tokens of the `CaptionDecoder`.
Held-out objects (e.g. "red circle") never appear in training images; every test image contains one of them.

```
# Check the generated images only
python train_multi_captioner.py --plot-dataset-only
# Load (and freeze) conv0-2 from a CLIP checkpoint, train conv3 and the decoder
python train_multi_captioner.py --checkpoint-path out_clip/<run>/clip_epoch_020.pt
# Train everything from scratch
python train_multi_captioner.py
```

Shared helpers of both captioning scripts are in `captioning.py`.

## Visual question answering

`train_vqa.py` trains a decoder to answer questions about the two-shape images (data set in `data/vqa_shapes.py`),
e.g. "what color is the star ?" -> "magenta" or "what is left of the green square ?" -> "blue star".
The decoder input is the image tokens, the question as prompt, and the answer:
`<pad> ... <bos> what color is the star ? <ans> magenta <eos>`.
The loss is computed on the answer only. The image encoder comes from a `train_multi_captioner.py` checkpoint
and is frozen by default.
Besides the accuracy per question type, the "blind" accuracy (with empty images) shows how many answers
can be guessed from the question alone.

```
python train_vqa.py --plot-dataset-only                     # check questions and answers
python train_vqa.py --checkpoint-path out_multi_captioner/<run>/captioner_epoch_020.pt
python train_vqa.py --question-types color shape            # only some question types
```

Location questions can be answered by finding the object's color only, unless both objects have the same color
("location same color" in the log). `--same-color-fraction 0.4` makes such images more frequent in training:
```
python train_vqa.py --same-color-fraction 0.4
python train_vqa.py --resume-from out_vqa/<run>/captioner_epoch_100.pt --same-color-fraction 0.4 --epochs 20
```

## Text to image (step 1: deterministic decoder)

`train_text_to_image.py` trains an `ImageDecoder` (`vlm_models.py`) which turns a caption such as
"red circle top-left" into a 64 px image: text embedding -> MLP -> 4x4 feature map -> upsample + conv -> image.
The caption is encoded by the frozen text encoder of a CLIP checkpoint (or a new `TextEncoder`, `--text-encoder scratch`).
The loss is a pixel loss (`--loss mse` or `l1`) against a real image of the caption.

Since one caption fits many images (size and position of the shape vary), a deterministic model can at best
produce the pixel-wise mean (MSE) or median (L1) of all images of a caption: blurry instead of a real sample.
After every epoch, `figures/generated_held_out_epoch_NNN.png` and `figures/generated_train_epoch_NNN.png` show each generated image next to that mean, median, and real samples.
The CLIP checkpoint also judges the generated images: zero-shot classification gives color, shape and position accuracy.

```
python train_text_to_image.py                                 # frozen CLIP text encoder, MSE
python train_text_to_image.py --loss l1                       # sharper (median instead of mean)
python train_text_to_image.py --text-encoder scratch          # learn the text encoder from scratch
```

## Diffusion in 2D (toy)

`diffusion_2d_toy.py` is the smallest possible DDPM: the data are 2D points (`--data spiral | gaussians | moons`),
the model is an MLP which predicts the added noise from the noisy point x_t and the step t (MSE loss).
Sampling starts from pure noise and removes the predicted noise step by step, T = 200 steps.
Two samplers use the same trained model: DDPM (fresh noise in every step) and DDIM (`--sampler ddim`,
deterministic with `--eta 0`, and with fewer steps via `--sampling-steps`). Training runs on the CPU (default) or with `--device mps` on the Mac GPU.

- `process.svg`: forward process (data -> noise) and sampling (noise -> data)
- `trajectories.svg`: paths of single points during sampling
- `samplers.svg`: DDPM, DDPM without fresh noise, and DDIM with 200, 20 and 5 steps, from the same starting noise
- `x0_predictions.svg`: noisy points x_t and the model's guess of the clean point; at high noise it moves towards the mean of the data,
  the same averaging as in the deterministic text-to-image decoder

```
python diffusion_2d_toy.py
python diffusion_2d_toy.py --data gaussians --n-steps 50 --beta-start 2e-3 --beta-end 0.4
python diffusion_2d_toy.py --checkpoint out_diffusion_2d/<run>/model.pt --train-steps 5000   # 5000 more steps
python diffusion_2d_toy.py --checkpoint out_diffusion_2d/<run>/model.pt --train-steps 0      # figures only
python diffusion_2d_toy.py --checkpoint out_diffusion_2d/<run>/model.pt --train-steps 0 --sampler ddim --sampling-steps 20
```

`compare_diffusion_models.py` runs several trained 2D models on the exact same starting points (`--start noise | spiral | gaussians | moons`) and colors every point
by the direction of its starting point (one row per sampler, DDPM and DDIM):

```
python compare_diffusion_models.py out_diffusion_2d/<spiral run>/model.pt out_diffusion_2d/<moons run>/model.pt
```

## Image diffusion

`train_diffusion_images.py` trains a diffusion model on images: the same algorithm as the 2D toy, with a `UNet`
(`vlm_models.py`, about 1.2M parameters) instead of the MLP. The noise schedule and the samplers (DDPM, DDIM)
are shared in `diffusion.py`. Unconditional for now: no caption or label goes into the model.

- `--caption "red circle top-left"`: train on one caption only. Does diffusion draw sharp circles of different
  sizes and positions, where the deterministic decoder (`train_text_to_image.py`) drew a blurry average?
- `--dataset mnist`: the same model on MNIST (28x28, grey).
- `--attention`: self-attention at the lowest resolution (8x8), between the two middle blocks. Every position
  can read from every other one, so e.g. both halves of a large shape agree on one color (conv layers only see
  their neighborhood). Adds about 17k parameters.

After every epoch, `figures/samples_epoch_NNN.png` shows generated images (always from the same starting noise).
For the shapes, the log compares generated with real images: off-palette pixels (0% for real images, high for
blurry ones), mixed colors (shapes with two colors, e.g. half blue, half green; 0% for real images),
and mean ± std of size and position of the shape (the std shows the variety).
The statistics use the `--n-eval` generated images (default 128, so one mixed image is 0.8%).

```
python train_diffusion_images.py --caption "red circle top-left"
python train_diffusion_images.py --dataset mnist
python train_diffusion_images.py --checkpoint out_diffusion_images/<run>/model_epoch_020.pt --epochs 10   # 10 more
```
