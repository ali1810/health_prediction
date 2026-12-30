"""
Inference for the convolutional autoencoders in this repository.

The four .h5 files were produced with Keras 2.3.1 / TensorFlow 1.x. Rather than
pin that stack, this module reads the weights straight out of the HDF5 file and
runs the forward pass in PyTorch. The architecture is small and fully specified
by the file's own `model_config`, so the reimplementation is exact rather than
approximate; `tests/test_parity.py` checks it against Keras when TensorFlow is
available, and checks shapes and parameter counts when it is not.

Architecture (identical for all four organs, 13,939 parameters):

    input 48x48x3
      Conv 3x3 x32  same  relu   ->  MaxPool 2  -> 24
      Conv 3x3 x16  same  relu   ->  MaxPool 2  -> 12
      Conv 3x3  x8  same  relu   ->  MaxPool 2  ->  6     bottleneck 6x6x8 = 288
      Conv 3x3  x8  same  relu   ->  Upsample 2 -> 12
      Conv 3x3 x16  same  relu   ->  Upsample 2 -> 24
      Conv 3x3 x32  same  relu   ->  Upsample 2 -> 48
      Conv 3x3  x3  same  sigmoid
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Encoder/decoder filter counts, in order, as stored in the checkpoints.
_LAYERS = [
    ("Conv1_encoder", 32, "pool"),
    ("Conv2_encoder", 16, "pool"),
    ("Conv3_encoder", 8, "pool"),
    ("Conv5_Decoder", 8, "up"),
    ("Conv6_Decoder", 16, "up"),
    ("Conv7_Decoder_without_padding", 32, "up"),   # name is a misnomer: padding is 'same'
    ("Conv8_Decoder_Final_decoder", 3, None),
]

INPUT_SIZE = 48


class CAE(nn.Module):
    """The autoencoder, with weights loaded from a Keras HDF5 checkpoint."""

    def __init__(self, weights: dict[str, tuple[np.ndarray, np.ndarray]]):
        super().__init__()
        self.ops = []
        convs = []
        in_ch = 3
        for name, out_ch, follow in _LAYERS:
            kernel, bias = weights[name]
            # Keras stores (kh, kw, in, out); torch wants (out, in, kh, kw).
            conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
            conv.weight.data = torch.from_numpy(
                np.ascontiguousarray(kernel.transpose(3, 2, 0, 1))
            ).float()
            conv.bias.data = torch.from_numpy(np.ascontiguousarray(bias)).float()
            convs.append(conv)
            self.ops.append((len(convs) - 1, follow))
            in_ch = out_ch
        self.convs = nn.ModuleList(convs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = len(self.convs) - 1
        for i, follow in self.ops:
            x = self.convs[i](x)
            x = torch.sigmoid(x) if i == last else F.relu(x)
            if follow == "pool":
                x = F.max_pool2d(x, 2)
            elif follow == "up":
                x = F.interpolate(x, scale_factor=2, mode="nearest")
        return x


def read_keras_weights(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pull (kernel, bias) arrays out of a Keras 2.3 HDF5 checkpoint."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with h5py.File(str(path), "r") as f:
        group = f["model_weights"]
        for layer in group:
            sub = group[layer]
            kernel = bias = None
            for key in sub:
                inner = sub[key]
                for leaf in inner:
                    arr = np.array(inner[leaf])
                    if leaf.startswith("kernel"):
                        kernel = arr
                    elif leaf.startswith("bias"):
                        bias = arr
            if kernel is not None and bias is not None:
                out[layer] = (kernel, bias)
    return out


def architecture_from_checkpoint(path: str | Path) -> list[dict]:
    """The layer list the checkpoint itself declares, for documentation and tests."""
    with h5py.File(str(path), "r") as f:
        config = f.attrs["model_config"]
    if isinstance(config, bytes):
        config = config.decode()
    return json.loads(config)["config"]["layers"]


def load_model(path: str | Path) -> CAE:
    model = CAE(read_keras_weights(path))
    model.eval()
    return model


@torch.no_grad()
def reconstruction_error(model: CAE, batch: np.ndarray) -> np.ndarray:
    """
    Per-image mean squared reconstruction error.

    `batch` is (N, 48, 48, 3), float in [0, 1], in the same colour space the
    model was trained on (see preprocess.py -- it is LAB, not RGB).
    """
    x = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).float()
    y = model(x)
    return ((x - y) ** 2).mean(dim=(1, 2, 3)).numpy()


def count_parameters(model: CAE) -> int:
    return sum(p.numel() for p in model.parameters())
