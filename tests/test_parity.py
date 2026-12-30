"""
Checks that the PyTorch reimplementation matches what the checkpoints declare.

Run:  python tests/test_parity.py

Without TensorFlow installed it verifies everything that can be verified from
the checkpoint alone: the declared architecture, the parameter count, output
shape, and the sigmoid output range. If TensorFlow happens to be importable it
additionally compares the forward pass against Keras numerically.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import cae  # noqa: E402

EXPECTED_LAYERS = [
    ("InputLayer", None), ("Conv2D", 32), ("MaxPooling2D", None), ("Conv2D", 16),
    ("MaxPooling2D", None), ("Conv2D", 8), ("MaxPooling2D", None), ("Conv2D", 8),
    ("UpSampling2D", None), ("Conv2D", 16), ("UpSampling2D", None), ("Conv2D", 32),
    ("UpSampling2D", None), ("Conv2D", 3),
]
EXPECTED_PARAMS = 13939

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


def main() -> int:
    checkpoints = sorted(ROOT.glob("models/*.h5")) or sorted(ROOT.glob("*.h5"))
    if not checkpoints:
        print("no .h5 checkpoints found"); return 1

    for ckpt in checkpoints:
        print(f"\n{ckpt.name}")
        layers = cae.architecture_from_checkpoint(ckpt)
        got = [(L["class_name"], L["config"].get("filters")) for L in layers]
        check("declared architecture", got == EXPECTED_LAYERS)

        pads = {L["config"].get("padding") for L in layers if L["class_name"] == "Conv2D"}
        check("every conv uses 'same' padding", pads == {"same"},
              "(the layer named ..._without_padding does not mean what it says)")

        model = cae.load_model(ckpt)
        n = cae.count_parameters(model)
        check("parameter count", n == EXPECTED_PARAMS, f"{n}")

        x = np.random.default_rng(0).random((3, 48, 48, 3)).astype("float32")
        err = cae.reconstruction_error(model, x)
        check("reconstruction error is per-image", err.shape == (3,), str(err.shape))

        import torch
        with torch.no_grad():
            y = model(torch.from_numpy(x.transpose(0, 3, 1, 2)).float())
        check("output shape equals input shape", tuple(y.shape) == (3, 3, 48, 48), str(tuple(y.shape)))
        check("output within sigmoid range", bool(y.min() >= 0 and y.max() <= 1),
              f"{float(y.min()):.3f}..{float(y.max()):.3f}")

        try:
            import tensorflow as tf  # noqa: F401
            from tensorflow.keras.models import load_model as keras_load
        except Exception:
            print("  SKIP  numeric parity against Keras (TensorFlow not installed)")
            continue
        keras_model = keras_load(str(ckpt), compile=False)
        ref = keras_model.predict(x, verbose=0)
        mine = y.numpy().transpose(0, 2, 3, 1)
        diff = float(np.abs(ref - mine).max())
        check("numeric parity with Keras", diff < 1e-4, f"max abs diff {diff:.2e}")

    print("\n" + ("all checks passed" if not failures else f"{len(failures)} check(s) failed"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
