import torch
import torch.nn as nn


class ImageEncoder(nn.Module):
    def __init__(self, img_channels=1, img_size=28, latent_dims=128):
        """CNN encoder for square images.

        :param img_channels: number of image channels (1 for grayscale, 3 for color)
        :param img_size: number of pixels on one side of the square image
        :param latent_dims: dimension of the encoder output
        """
        super().__init__()
        self.conv0 = nn.Conv2d(img_channels, 8, 5, 1, padding=0)
        self.bn0 = nn.BatchNorm2d(8)
        self.conv1 = nn.Conv2d(8, 16, 5, 2, padding=0)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 5, 2, padding=0)
        self.bn2 = nn.BatchNorm2d(32)

        spatial_dim = (img_size / 4 - 4)
        n_conv_out_vals = 32 * int(spatial_dim * spatial_dim)
        self.fc1 = nn.Linear(n_conv_out_vals, latent_dims)
        self.latent_dim = latent_dims

    def forward(self, x):
        x = self.conv0(x)
        x = self.bn0(x)
        x = nn.functional.leaky_relu(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.leaky_relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.functional.leaky_relu(x)
        x = torch.flatten(x, 1)
        return self.fc1(x)


class SpatialImageEncoder(nn.Module):
    """CNN encoder which returns a grid of feature vectors ("visual tokens") instead of one vector.

    conv0-2 are identical to ImageEncoder, so their weights can be loaded from an ImageEncoder checkpoint.
    The fully connected layer is replaced by a fourth conv layer and an average pooling to a fixed grid,
    so the encoder works for any (large enough) image size.
    """

    # Layers shared with ImageEncoder
    PRETRAINED_LAYERS = ('conv0', 'bn0', 'conv1', 'bn1', 'conv2', 'bn2')

    def __init__(self, img_channels=3, out_channels=64, grid_size=4):
        """
        :param img_channels: number of image channels (1 for grayscale, 3 for color)
        :param out_channels: dimension of each visual token
        :param grid_size: the output grid has grid_size x grid_size tokens
        """
        super().__init__()
        self.conv0 = nn.Conv2d(img_channels, 8, 5, 1, padding=0)
        self.bn0 = nn.BatchNorm2d(8)
        self.conv1 = nn.Conv2d(8, 16, 5, 2, padding=0)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 5, 2, padding=0)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, out_channels, 5, 2, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.pool = nn.AdaptiveAvgPool2d(grid_size)
        self.latent_dim = out_channels
        self.n_tokens = grid_size * grid_size
        self.pretrained_layers_frozen = False

    def load_image_encoder_weights(self, state_dict):
        """Loads conv0-2 (and their BatchNorms) from an ImageEncoder state dict; fc1 is ignored."""
        state_dict = {
            name: value for name, value in state_dict.items()
            if name.split('.')[0] in self.PRETRAINED_LAYERS
        }
        self.load_state_dict(state_dict, strict=False)

    def freeze_pretrained_layers(self):
        """Stops training of conv0-2. Their BatchNorms stay in eval mode, see train()."""
        for name in self.PRETRAINED_LAYERS:
            getattr(self, name).requires_grad_(False)
        self.pretrained_layers_frozen = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.pretrained_layers_frozen:
            for name in self.PRETRAINED_LAYERS:
                getattr(self, name).eval()
        return self

    def token_grid_extent(self, image_size) -> tuple:
        """Returns the pixel range (start, end), in x and in y, to which the grid of visual tokens corresponds.

        Each token is placed at the center of its receptive field. Because the convs use no padding,
        the token grid does not cover the image evenly: e.g. for 128 px images and a 4x4 grid the token
        centers are at about 24, 48, 72 and 96 px.
        """
        # Center of the first conv output (offset) and distance between neighboring outputs (jump), in pixels
        offset, jump, size = 0.0, 1, image_size
        for conv in (self.conv0, self.conv1, self.conv2, self.conv3):
            kernel_size, stride = conv.kernel_size[0], conv.stride[0]
            offset += (kernel_size - 1) / 2 * jump
            jump *= stride
            size = (size - kernel_size) // stride + 1
        # AdaptiveAvgPool2d averages bin j over the conv outputs floor(j * size / grid) to ceil((j + 1) * size / grid)
        grid_size = self.pool.output_size if isinstance(self.pool.output_size, int) else self.pool.output_size[0]
        centers = []
        for j in range(grid_size):
            start, end = (j * size) // grid_size, -((-(j + 1) * size) // grid_size)
            # + 0.5: center of the pixel
            centers.append(offset + 0.5 + jump * (start + end - 1) / 2)
        spacing = centers[1] - centers[0] if grid_size > 1 else size * jump
        return centers[0] - spacing / 2, centers[-1] + spacing / 2

    def forward(self, x):
        """Returns visual tokens of shape (B, grid_size * grid_size, out_channels)."""
        for conv, bn in ((self.conv0, self.bn0), (self.conv1, self.bn1),
                         (self.conv2, self.bn2), (self.conv3, self.bn3)):
            x = nn.functional.leaky_relu(bn(conv(x)))
        x = self.pool(x)
        # (B, C, H, W) -> (B, H * W, C), tokens ordered row by row
        return x.flatten(2).transpose(1, 2)


class ProjectionHead(nn.Module):
    """MLP used to map encoder representations to contrastive space."""

    def __init__(self, input_dim, hidden_dim=256, output_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class LinearProjectionHead(nn.Module):
    """Linear projection into a shared multimodal embedding space."""

    def __init__(self, input_dim, output_dim=128):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)


class EmbeddingClassifier(nn.Module):
    """Small classifier operating on frozen image embeddings."""

    def __init__(self, input_dim, hidden_dim=64, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, embeddings):
        return self.net(embeddings)


class LinearEmbeddingClassifier(nn.Module):
    """Linear probe for evaluating the separability of image embeddings."""

    def __init__(self, input_dim, n_classes=10):
        super().__init__()
        self.linear = nn.Linear(input_dim, n_classes)

    def forward(self, embeddings):
        return self.linear(embeddings)


class TextEncoder(nn.Module):
    """Simple text encoder using token embeddings and mean pooling."""

    def __init__(self, vocab_size, embedding_dim=64, padding_idx=0):
        super().__init__()
        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )

    def forward(self, token_ids):
        token_vectors = self.token_embedding(token_ids)
        non_padding = token_ids != self.token_embedding.padding_idx
        non_padding = non_padding.unsqueeze(-1)
        summed_vectors = (token_vectors * non_padding).sum(dim=1)
        token_counts = non_padding.sum(dim=1).clamp_min(1)
        return summed_vectors / token_counts


class CaptionDecoder(nn.Module):
    """Small decoder-only transformer that generates a caption from an image embedding.

    The image embedding is projected to one "visual token" which is put in front of the caption tokens:
        input:  [IMG] <bos> red   circle
        output:   -   red   circle <eos>
    A causal mask makes sure that every position only sees the image and the tokens before it.

    Several visual tokens (e.g. from SpatialImageEncoder) are handled the same way: [IMG_1] ... [IMG_N] <bos> ...
    The visual tokens see each other, the caption tokens see all visual tokens and the tokens before them.

    For question answering, the text starts with a prompt, e.g. "<bos> what color is the star ? <ans>",
    and generate() continues after it. <pad> tokens (e.g. to align prompts of different lengths) are never attended to.
    """

    def __init__(self, vocab_size, image_dim, d_model=64, n_heads=4, n_layers=2,
                 max_length=8, dropout=0.1, padding_idx=0, n_image_tokens=1):
        """
        :param vocab_size: number of tokens in the vocabulary (incl. <bos> and <eos>)
        :param image_dim: dimension of the incoming image embedding
        :param d_model: width of the transformer
        :param n_heads: number of attention heads
        :param n_layers: number of transformer layers
        :param max_length: maximum number of text tokens fed to the decoder (incl. <bos> and a prompt)
        :param dropout: dropout probability inside the transformer
        :param padding_idx: index of the <pad> token
        :param n_image_tokens: number of visual tokens per image
        """
        super().__init__()
        self.image_projection = nn.Linear(image_dim, d_model)
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        # The image tokens in front of the caption also get a learned position embedding. For a grid of
        # visual tokens, every grid cell has its own index, so this also tells the decoder where a token is.
        self.position_embedding = nn.Embedding(max_length + n_image_tokens, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        # A decoder-only transformer is a stack of self-attention layers with a causal mask.
        # Without cross-attention, nn.TransformerEncoder is exactly that.
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)
        self.max_length = max_length
        self.n_image_tokens = n_image_tokens

    def embed(self, image_features, input_ids) -> tuple:
        """Returns the transformer input (visual tokens followed by caption tokens) and the attention masks.

        image_features has shape (B, D) for one visual token or (B, n_image_tokens, D).

        :return: (tuple) input x of shape (B, L, d_model), attention mask (L, L), and padding mask (B, L)
            which blocks attention to <pad> tokens (None if input_ids contains no <pad>)
        """
        if image_features.dim() == 2:
            image_features = image_features.unsqueeze(1)
        image_tokens = self.image_projection(image_features)
        x = torch.cat([image_tokens, self.token_embedding(input_ids)], dim=1)
        positions = torch.arange(x.size(1), device=x.device)
        x = x + self.position_embedding(positions)
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device)
        # The visual tokens may attend to each other (for one token this changes nothing)
        mask[:self.n_image_tokens, :self.n_image_tokens] = 0.0
        padding = input_ids == self.token_embedding.padding_idx
        padding_mask = None
        if padding.any():
            # Same type as mask (float, -inf = blocked); the visual tokens are never padding
            padding_mask = torch.zeros(x.shape[:2], device=x.device)
            padding_mask[:, self.n_image_tokens:] = padding.float().masked_fill(padding, float('-inf'))
        return x, mask, padding_mask

    def forward(self, image_features, input_ids):
        """Returns next-token logits of shape (B, T, vocab_size) for input_ids of shape (B, T).

        image_features has shape (B, D) for one visual token or (B, n_image_tokens, D).
        """
        x, mask, padding_mask = self.embed(image_features, input_ids)
        x = self.transformer(x, mask=mask, src_key_padding_mask=padding_mask)
        # Drop the image positions: output i predicts the token following input_ids[:, i]
        return self.output(self.norm(x[:, self.n_image_tokens:]))

    @torch.no_grad()
    def attention_maps(self, image_features, input_ids) -> list:
        """Returns the attention weights of every layer, for analysis only (call in eval mode).

        nn.TransformerEncoderLayer computes its attention with need_weights=False, so the weights are
        computed here a second time, with the same inputs, by calling the layer's attention module directly.

        :return: (list) one tensor per layer of shape (B, n_heads, L, L) with L = n_image_tokens + T.
            Entry [b, h, i, j] is how much position i attends to position j.
        """
        x, mask, padding_mask = self.embed(image_features, input_ids)
        maps = []
        for layer in self.transformer.layers:
            # norm_first=True: the attention sees the normalized layer input
            h = layer.norm1(x)
            _, weights = layer.self_attn(
                h, h, h, attn_mask=mask, key_padding_mask=padding_mask,
                need_weights=True, average_attn_weights=False,
            )
            maps.append(weights)
            x = layer(x, src_mask=mask, src_key_padding_mask=padding_mask)
        return maps

    @torch.no_grad()
    def generate(self, image_features, prompt, eos_id):
        """Greedy decoding, continuing after the prompt.

        :param prompt: (int | torch.Tensor) the <bos> id (captioning), or prompt token ids of shape (B, P),
            e.g. "<bos> what color is the star ? <ans>". Prompts of different lengths must be padded on the
            left with <pad>, so that all of them end at the same position.
        :return: (torch.Tensor) generated token ids (B, <= max_length - P + 1), without the prompt
        """
        batch_size = image_features.size(0)
        if isinstance(prompt, int):
            prompt = torch.full((batch_size, 1), prompt, dtype=torch.long, device=image_features.device)
        token_ids = prompt
        finished = torch.zeros(batch_size, dtype=torch.bool, device=image_features.device)
        # The last generated token is never fed back, so at most max_length tokens are fed to the decoder
        for _ in range(self.max_length - prompt.size(1) + 1):
            next_ids = self(image_features, token_ids)[:, -1].argmax(dim=-1)
            # Captions which are already finished just keep on producing <eos>
            next_ids = next_ids.masked_fill(finished, eos_id)
            token_ids = torch.cat([token_ids, next_ids.unsqueeze(1)], dim=1)
            finished |= next_ids == eos_id
            if finished.all():
                break
        return token_ids[:, prompt.size(1):]


class ImageDecoder(nn.Module):
    """Generates an image from an embedding (e.g. a text embedding): roughly the reverse of ImageEncoder.

        embedding -> MLP -> feature map (base_channels, 4, 4)
                  -> n x [upsample x2, conv 3x3, BatchNorm, LeakyReLU]   (4 -> 8 -> ... -> img_size)
                  -> conv 3x3 to img_channels -> sigmoid

    The sigmoid keeps the pixel values in [0, 1], the same range as transforms.ToTensor().
    Upsampling followed by a conv is used instead of a transposed conv, which tends to produce checkerboard artifacts.
    The model is deterministic: one embedding always gives the same image.
    """

    def __init__(self, input_dim, img_channels=3, img_size=64, base_channels=128, hidden_dim=256):
        """
        :param input_dim: dimension of the incoming embedding
        :param img_channels: number of image channels (3 for color)
        :param img_size: number of pixels on one side of the square output image; must be 4 * 2^n
        :param base_channels: channels of the 4x4 feature map; halved after every upsampling (at least 16)
        :param hidden_dim: width of the MLP hidden layer
        """
        super().__init__()
        n_upsamplings = (img_size // 4).bit_length() - 1
        if img_size < 4 or 4 * 2 ** n_upsamplings != img_size:
            raise ValueError(f'img_size must be 4 * 2^n, got {img_size}')
        self.base_channels = base_channels
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, base_channels * 4 * 4),
        )
        blocks = []
        channels = base_channels
        for _ in range(n_upsamplings):
            out_channels = max(channels // 2, 16)
            blocks += [
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(),
            ]
            channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.to_image = nn.Conv2d(channels, img_channels, 3, padding=1)

    def forward(self, embeddings):
        """Returns images of shape (B, img_channels, img_size, img_size) for embeddings of shape (B, input_dim)."""
        x = self.fc(embeddings).view(-1, self.base_channels, 4, 4)
        return torch.sigmoid(self.to_image(self.blocks(x)))


class TimeResidualBlock(nn.Module):
    """Two 3x3 convs with a residual connection; the time embedding is added between them.

        x -> GroupNorm -> SiLU -> conv -> (+ time embedding) -> GroupNorm -> SiLU -> dropout -> conv -> (+ x)

    GroupNorm instead of BatchNorm: it normalizes every image on its own, so the statistics do not depend
    on how noisy the other images of the batch are.
    """

    def __init__(self, in_channels, out_channels, time_dim, groups=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        # One value per channel, added to every pixel: tells the convs how noisy the input is
        self.time_projection = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        # The residual path needs a 1x1 conv when the number of channels changes
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_embedding):
        h = self.conv1(nn.functional.silu(self.norm1(x)))
        h = h + self.time_projection(time_embedding)[:, :, None, None]
        h = self.conv2(self.dropout(nn.functional.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Self-attention over the positions of a feature map: every position can read from every other position.

    A conv layer only sees its 3x3 neighborhood, so the two halves of a large shape hardly influence each other
    (e.g. the left half turns blue, the right half green). Here, the H*W positions are treated as tokens,
    as the words in a transformer: each one computes a query, a key and a value, and gets the average of all
    values, weighted by how well its query matches their keys. No mask, no positional embedding.

    Only used at low resolution: the score table has (H*W)^2 entries, 64 x 64 at 8x8.
    """

    def __init__(self, channels, n_heads=4, groups=8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        # Contains the query, key, value and output projections (4 linear layers of channels x channels)
        self.attention = nn.MultiheadAttention(channels, n_heads, batch_first=True)
        # Output projection starts at zero: at first the block passes its input unchanged (x + 0)
        nn.init.zeros_(self.attention.out_proj.weight)
        nn.init.zeros_(self.attention.out_proj.bias)

    def forward(self, x) -> torch.Tensor:
        """x: (B, C, H, W) -> same shape."""
        B, C, H, W = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)  # (B, H*W, C): one token per position
        out, _ = self.attention(tokens, tokens, tokens, need_weights=False)  # q, k, v all from the same tokens
        return x + out.transpose(1, 2).reshape(B, C, H, W)  # residual


class UNet(nn.Module):
    """Predicts the noise eps of a noisy image x_t at step t (the image version of NoisePredictor in the 2D toy).

    For 32x32 images and channel_multipliers (1, 2, 2), base_channels 32:

        x_t (C, 32, 32) -> conv -> 32 ch, 32x32 --[blocks]--------------------------skip------> concat --[blocks]--> conv -> eps
                                   down: 64 ch, 16x16 --[blocks]---------skip----> concat --[blocks]--> up
                                         down: 64 ch, 8x8 --[blocks]--skip-> concat --[blocks]--> up
                                                       middle: 2 blocks at 8x8 (attention in between)

    The way down sees larger and larger areas of the image (where is the shape?), the way up builds the
    full-resolution output, and the skip connections bring back the details of the way down.
    The time step t enters every block, as sinusoidal embedding followed by an MLP.

    The image size must be divisible by 2^(len(channel_multipliers) - 1), e.g. 32 or 28 (MNIST) for 3 levels.
    """

    def __init__(self, img_channels=3, base_channels=32, channel_multipliers=(1, 2, 2), n_blocks=2, dropout=0.0,
                 attention=False):
        """
        :param img_channels: channels of the image (3 for RGB, 1 for MNIST)
        :param base_channels: channels at full resolution; must be divisible by 8 (GroupNorm)
        :param channel_multipliers: channels of every resolution level, as multiples of base_channels
        :param n_blocks: residual blocks per level, on the way down and on the way up
        :param dropout: dropout inside the residual blocks
        :param attention: (bool) self-attention between the two middle blocks (lowest resolution)
        """
        super().__init__()
        # Local import: diffusion.py does not depend on this module, so there is no import cycle
        from diffusion import sinusoidal_embedding
        self.sinusoidal_embedding = sinusoidal_embedding
        self.base_channels = base_channels
        time_dim = 4 * base_channels
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim),
        )
        channels = [base_channels * multiplier for multiplier in channel_multipliers]
        block = lambda c_in, c_out: TimeResidualBlock(c_in, c_out, time_dim, dropout=dropout)

        self.input = nn.Conv2d(img_channels, channels[0], 3, padding=1)
        self.down_blocks, self.downsamples = nn.ModuleList(), nn.ModuleList()
        current = channels[0]
        for level, level_channels in enumerate(channels):
            self.down_blocks.append(nn.ModuleList(
                block(current if index == 0 else level_channels, level_channels) for index in range(n_blocks)
            ))
            current = level_channels
            is_last = level == len(channels) - 1
            # A stride-2 conv halves the resolution (28 -> 14 -> 7 or 32 -> 16 -> 8)
            self.downsamples.append(nn.Identity() if is_last else nn.Conv2d(current, current, 3, stride=2, padding=1))

        self.middle = nn.ModuleList([block(current, current), block(current, current)])
        # A separate attribute (not inside self.middle): models without attention keep their parameter names
        self.middle_attention = SelfAttention(current) if attention else nn.Identity()

        self.up_blocks, self.upsamples = nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(len(channels))):
            level_channels = channels[level]
            # The first block of a level also gets the skip connection of the same level (concatenated)
            self.up_blocks.append(nn.ModuleList(
                block(current + level_channels if index == 0 else level_channels, level_channels)
                for index in range(n_blocks)
            ))
            current = level_channels
            self.upsamples.append(nn.Identity() if level == 0 else nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(current, current, 3, padding=1),
            ))

        self.output = nn.Sequential(
            nn.GroupNorm(8, current), nn.SiLU(), nn.Conv2d(current, img_channels, 3, padding=1),
        )

    def forward(self, x, t):
        """Returns the predicted noise, same shape as x (B, C, H, W). t: steps (B,)."""
        time_embedding = self.time_mlp(self.sinusoidal_embedding(t, self.base_channels))
        h = self.input(x)
        skips = []
        for blocks, downsample in zip(self.down_blocks, self.downsamples):
            for block in blocks:
                h = block(h, time_embedding)
            skips.append(h)
            h = downsample(h)
        h = self.middle[0](h, time_embedding)
        h = self.middle_attention(h)
        h = self.middle[1](h, time_embedding)
        for blocks, upsample in zip(self.up_blocks, self.upsamples):
            h = torch.cat([h, skips.pop()], dim=1)
            for block in blocks:
                h = block(h, time_embedding)
            h = upsample(h)
        return self.output(h)
