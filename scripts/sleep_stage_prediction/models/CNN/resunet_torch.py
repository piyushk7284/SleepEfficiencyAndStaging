"""
PyTorch implementation of ResUNet that mirrors the TensorFlow/Keras version
in ``resunet.py`` layer-for-layer.

All tensors use the native PyTorch **NCHW** layout (channels-first).
The ``forward`` method expects input of shape ``(N, C, H, W)`` and returns
output of shape ``(N, num_outputs, num_classes)``.

Key design choices for 1-to-1 weight transfer from the TF checkpoint:

* Layer ordering inside ``conv_block`` is  Conv → activation → BN  (same as TF).
* Bias is enabled on every Conv (Keras default).
* BatchNorm eps=1e-3, momentum=0.01  (Keras defaults: epsilon=1e-3, momentum=0.99
  which maps to PyTorch momentum=1-0.99=0.01).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def determine_depth(temporal_shape: int, temporal_max_pool_size: int) -> int:
    """Mirrors the TF ``determine_depth`` function."""
    depth = 0
    while temporal_shape % 2 == 0:
        depth += 1
        temporal_shape /= round(temporal_max_pool_size)
    depth -= 1
    return depth


def _get_activation(name: str):
    """Return a PyTorch activation **module** matching the Keras string."""
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    elif name == "relu":
        return nn.ReLU(inplace=False)
    elif name == "elu":
        return nn.ELU(inplace=False)
    elif name == "sigmoid":
        return nn.Sigmoid()
    elif name == "softmax":
        # Keras Dense with softmax applies along last axis
        return nn.Softmax(dim=-1)
    else:
        raise ValueError(f"Unsupported activation: {name}")


# ---------------------------------------------------------------------------
#  StochasticDepth  (matches tensorflow_addons.layers.StochasticDepth)
# ---------------------------------------------------------------------------

class StochasticDepth(nn.Module):
    """Drop-path / stochastic depth.

    During **training**, the residual branch ``x_residual`` is dropped
    entirely with probability ``1 - survival_probability``, and scaled
    by ``1 / survival_probability`` when kept (like inverted dropout).
    During **eval** the residual is simply added.

    This matches the TensorFlow-Addons implementation.
    """

    def __init__(self, survival_probability: float = 0.9):
        super().__init__()
        self.survival_probability = survival_probability

    def forward(self, x_shortcut: torch.Tensor, x_residual: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x_shortcut + x_residual

        # binary mask: keep / drop the whole sample in the batch
        batch_size = x_residual.shape[0]
        random_tensor = torch.rand(batch_size, *([1] * (x_residual.ndim - 1)),
                                   device=x_residual.device, dtype=x_residual.dtype)
        keep_mask = (random_tensor < self.survival_probability).float()
        return x_shortcut + x_residual * keep_mask / self.survival_probability


# ---------------------------------------------------------------------------
#  ConvBlock  (mirrors ``conv_block`` in resunet.py)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Single conv-block used in the encoder, bottleneck, and decoder.

    Architecture (NCHW tensors):
        x  ──► Conv2D(features, kernel_size) ──► activation ──► BN ──► x_
        │                                                                │
        └── (optional 1×1 Conv if C mismatch) ──────────────────────────►+
                                                          (residual / stoch-depth)

    All tensors use native PyTorch NCHW layout.
    """

    def __init__(self, in_channels: int, features: int, kernel_size,
                 activation: str = "gelu", weight_decay: float = 0.0,
                 residual: bool = True, stochastic_depth: bool = True):
        super().__init__()
        self.residual = residual

        kh, kw = kernel_size
        # Main branch: Conv → activation → BN  (mirrors TF)
        self.conv = nn.Conv2d(in_channels, features, kernel_size=(kh, kw),
                              padding="same", bias=True)
        self.act = _get_activation(activation)
        self.bn = nn.BatchNorm2d(features, eps=1e-3, momentum=0.01)

        # Shortcut projection (1×1 conv) when channel counts differ
        self.shortcut_conv = None
        if residual and in_channels != features:
            self.shortcut_conv = nn.Conv2d(in_channels, features,
                                           kernel_size=(1, 1), padding="same",
                                           bias=True)

        # Residual merging
        self.stochastic_depth = None
        if residual and stochastic_depth:
            self.stochastic_depth = StochasticDepth(survival_probability=0.9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is expected in **NCHW** layout."""
        # Main branch
        x_ = self.conv(x)                               # Conv2D
        x_ = self.act(x_)                               # activation
        x_ = self.bn(x_)                                # BN

        if not self.residual:
            return x_

        # Shortcut
        shortcut = x
        if self.shortcut_conv is not None:
            shortcut = self.shortcut_conv(shortcut)

        if self.stochastic_depth is not None:
            return self.stochastic_depth(shortcut, x_)
        else:
            return shortcut + x_


# ---------------------------------------------------------------------------
#  ResUNetTorch  (mirrors the TF functional model)
# ---------------------------------------------------------------------------

class ResUNetTorch(nn.Module):
    """PyTorch mirror of the Keras ``ResUNet`` model.

    All intermediate tensors use native PyTorch **NCHW** order.
    The ``forward`` method accepts ``(N, C, H, W)`` tensors and returns
    ``(N, num_outputs, num_classes)``.
    """

    def __init__(self,
                 input_shape,
                 num_classes: int,
                 num_outputs: int,
                 depth: int = None,
                 init_filter_num: int = 8,
                 filter_increment_factor: float = 2 ** (1 / 3),
                 kernel_size=(16, 1),
                 max_pool_size=(2, 1),
                 activation: str = "gelu",
                 output_layer: str = "sigmoid",
                 weight_decay: float = 0.0,
                 residual: bool = False,
                 stochastic_depth: bool = False):
        super().__init__()

        self.input_shape = tuple(input_shape)        # (T, F, C) or (T, F)
        self.num_classes = num_classes
        self.num_outputs = num_outputs
        self.activation_name = activation
        self.output_layer_name = output_layer

        if depth is None:
            depth = determine_depth(temporal_shape=input_shape[0],
                                    temporal_max_pool_size=max_pool_size[0])
        self.depth = depth

        # ---- zero-padding bookkeeping ----
        zeros_to_add = int(2 ** (np.ceil(np.log2(input_shape[0]))) - input_shape[0])
        if (zeros_to_add > 0) and (zeros_to_add / 2 == zeros_to_add // 2):
            self.zeros_to_add = zeros_to_add
        else:
            self.zeros_to_add = 0

        # We will build all sub-modules in order and register them with
        # nn.ModuleList so they participate in ``state_dict`` correctly.

        in_channels = input_shape[-1] if len(input_shape) == 3 else input_shape[1]
        features = init_filter_num
        ks = list(kernel_size)
        mps = list(max_pool_size)

        # book-keeping lists (not nn parameters)
        self._features_list = []
        self._kernel_size_list = []
        self._max_pool_size_list = []

        # ======================= ENCODER ==================================
        self.encoder_conv_blocks = nn.ModuleList()
        self.encoder_down_convs = nn.ModuleList()
        self.encoder_down_bns = nn.ModuleList()

        # Track spatial dims (H=time, W=freq) to adjust kernel_size,
        # exactly like the TF code does (which tracks x.shape[1:3] in NHWC).
        h = input_shape[0] + self.zeros_to_add  # temporal dim after padding
        w = input_shape[1]                      # frequency dim

        for i in range(depth):
            self._features_list.append(int(features))
            self._kernel_size_list.append(tuple(ks))
            self._max_pool_size_list.append(tuple(mps))

            # conv_block
            self.encoder_conv_blocks.append(
                ConvBlock(in_channels=in_channels, features=int(features),
                          kernel_size=ks, activation=activation,
                          weight_decay=weight_decay, residual=residual,
                          stochastic_depth=stochastic_depth)
            )
            in_channels = int(features)
            features *= filter_increment_factor

            # downsampling strided conv + BN
            self.encoder_down_convs.append(
                nn.Conv2d(in_channels, int(features),
                          kernel_size=(mps[0], mps[1]),
                          stride=(mps[0], mps[1]),
                          padding=0, bias=True)
            )
            self.encoder_down_bns.append(
                nn.BatchNorm2d(int(features), eps=1e-3, momentum=0.01)
            )
            in_channels = int(features)

            # update spatial dims after stride
            h = h // mps[0]
            w = max(w // mps[1], 1)

            # update kernel_size exactly like TF code
            ks = [min(k, dim) for k, dim in zip(ks, [h, w])]
            if w / mps[1] < 1:
                mps = [mps[0], 1]

        # ======================= BOTTLENECK ===============================
        self.bottleneck = ConvBlock(in_channels=in_channels,
                                   features=int(features),
                                   kernel_size=ks, activation=activation,
                                   weight_decay=weight_decay,
                                   residual=residual,
                                   stochastic_depth=False)
        in_channels = int(features)

        # ======================= DECODER ==================================
        self.decoder_up_convs = nn.ModuleList()
        self.decoder_up_bns = nn.ModuleList()
        self.decoder_conv_blocks = nn.ModuleList()

        for i in reversed(range(depth)):
            feat_i = self._features_list[i]
            mps_i = self._max_pool_size_list[i]
            ks_i = self._kernel_size_list[i]

            # ConvTranspose2d (upsample)
            self.decoder_up_convs.append(
                nn.ConvTranspose2d(in_channels, feat_i,
                                   kernel_size=(int(mps_i[0]), int(mps_i[1])),
                                   stride=(int(mps_i[0]), int(mps_i[1])),
                                   padding=0, bias=True)
            )
            self.decoder_up_bns.append(
                nn.BatchNorm2d(feat_i, eps=1e-3, momentum=0.01)
            )

            # after concatenation with skip: channels = feat_i (up) + feat_i (skip)
            concat_channels = feat_i + feat_i

            self.decoder_conv_blocks.append(
                ConvBlock(in_channels=concat_channels, features=feat_i,
                          kernel_size=ks_i, activation=activation,
                          weight_decay=weight_decay, residual=residual,
                          stochastic_depth=stochastic_depth)
            )
            in_channels = feat_i

        # ======================= OUTPUT HEAD ==============================
        # After decoder, shape is (N, C, H, W) where H=time, W=freq.
        # We slice off zero-padding along H, then reshape to (N, C*W, H)
        # for the Conv1D layers.

        # Compute the channel dim of the last decoder output
        final_c = self._features_list[0]  # first encoder level features
        final_w = input_shape[1]          # frequency dim is restored
        head_in = final_c * final_w       # after reshape to 3D

        self.head_conv1d_1 = nn.Conv1d(head_in, init_filter_num,
                                       kernel_size=1, padding=0, bias=True)
        self.head_act1 = _get_activation(activation)

        # average pooling
        pool_size = input_shape[0] // num_outputs
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_size) if pool_size > 0 else None

        self.head_conv1d_2 = nn.Conv1d(init_filter_num, num_classes,
                                       kernel_size=1, padding=0, bias=True)
        self.head_act2 = _get_activation(activation)

        # Final dense (applied point-wise)
        self.head_dense = nn.Linear(num_classes, num_classes, bias=True)
        self.output_act = _get_activation(output_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape ``(N, C, H, W)``  — **NCHW** layout,
            e.g. ``(batch, channels, time, freq)``.

        Returns
        -------
        Tensor of shape ``(N, num_outputs, num_classes)``.
        """
        # ---- zero-pad (temporal / H dimension, symmetric) ----
        if self.zeros_to_add > 0:
            pad_half = self.zeros_to_add // 2
            # F.pad pads last dims first: (W_left, W_right, H_top, H_bot)
            x = F.pad(x, (0, 0, pad_half, pad_half))

        # ---- Encoder ----
        skips = []
        for i in range(self.depth):
            x = self.encoder_conv_blocks[i](x)           # conv_block (NCHW)
            skips.append(x)

            # down-sample via strided conv
            x = self.encoder_down_convs[i](x)
            x = self.encoder_down_bns[i](x)

        # ---- Bottleneck ----
        x = self.bottleneck(x)

        # ---- Decoder ----
        for idx in range(self.depth):
            # upsample
            x = self.decoder_up_convs[idx](x)
            x = self.decoder_up_bns[idx](x)

            # skip index: last encoder skip first (reversed)
            skip_idx = self.depth - 1 - idx
            x = torch.cat([skips[skip_idx], x], dim=1)   # concat along C (NCHW)

            x = self.decoder_conv_blocks[idx](x)

        # ---- Slice off zero-padding along H (time) ----
        if self.zeros_to_add > 0:
            s = self.zeros_to_add // 2
            x = x[:, :, s:-s, :]                         # (N, C, T, W)

        # ---- Reshape to 3D: merge C and W, keep T as the sequence dim ----
        # x is (N, C, H, W) — we want (N, C*W, H) for Conv1d
        N, C, H, W = x.shape
        # Reshape: flatten C and W together.  To match TF's reshape which
        # merges the last two dims of (N, H, W, C) → (N, H, W*C), we need
        # to permute to (N, H, W, C) first, merge, then permute to (N, C*W, H).
        x = x.permute(0, 2, 3, 1)                        # (N, H, W, C)
        x = x.reshape(N, H, W * C)                       # (N, H, W*C)
        x = x.permute(0, 2, 1)                            # (N, W*C, H) — Conv1d format

        # ---- Conv1D layers ----
        x = self.head_conv1d_1(x)                          # (N, init_filter_num, T)
        x = self.head_act1(x)

        if self.avg_pool is not None:
            x = self.avg_pool(x)                           # (N, init_filter_num, num_outputs)

        x = self.head_conv1d_2(x)                          # (N, num_classes, num_outputs)
        x = self.head_act2(x)

        # ---- Dense + output activation ----
        # Transpose to (N, num_outputs, num_classes) for the Linear layer
        x = x.permute(0, 2, 1)                            # (N, num_outputs, num_classes)
        x = self.head_dense(x)                             # (N, num_outputs, num_classes)
        x = self.output_act(x)

        return x
