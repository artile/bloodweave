"""One Weave backbone attention projection: PyTorch CPU vs Core ML.

Requires torch, numpy, safetensors, and (on macOS) coremltools. This is a
standalone projection experiment, not a Weave inference implementation.
"""

import argparse
import sys


def safe_open(*args, **kwargs):
    from safetensors import safe_open as open_safetensors

    return open_safetensors(*args, **kwargs)


def projection_key(layer, projection):
    if layer < 0 or projection not in ("q", "k", "v", "o"):
        raise ValueError("layer must be nonnegative and projection one of q, k, v, o")
    return f"layers.{layer}.self_attn.{projection}_proj.weight"


def load_weight(path, layer, projection):
    key = projection_key(layer, projection)
    with safe_open(str(path), framework="pt", device="cpu") as tensors:
        if key not in tensors.keys():
            raise ValueError(f"tensor {key!r} not found in {path}")
        weight = tensors.get_tensor(key)
    if weight.ndim != 2:
        raise ValueError(f"{key} must be a 2-D weight matrix, got {weight.ndim}-D")
    return weight


def positive_int(value):
    number = int(value)
    if number < 1:
        raise ValueError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=".weights/backbone/model.safetensors")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--projection", choices=("q", "k", "v", "o"), default="q")
    parser.add_argument("--tokens", type=positive_int, default=8)
    parser.add_argument("--atol", type=float, default=0.05)
    parser.add_argument("--rtol", type=float, default=0.05)
    args = parser.parse_args(argv)
    if args.layer < 0 or args.atol < 0 or args.rtol < 0:
        parser.error("layer and tolerances must be nonnegative")
    if sys.platform != "darwin":
        parser.error("Core ML prediction requires macOS on Apple Silicon")

    import coremltools as ct
    import numpy as np
    import torch
    import torch.nn.functional as F

    weight = load_weight(args.weights, args.layer, args.projection).float().contiguous()

    class Projection(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.register_buffer("weight", w)

        def forward(self, x):
            return F.linear(x, self.weight)

    model = Projection(weight).eval()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((1, args.tokens, weight.shape[1]), generator=generator)
    with torch.no_grad():
        reference = model(x).numpy()
        traced = torch.jit.trace(model, x)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="hidden_states", shape=tuple(x.shape), dtype=np.float32)],
        outputs=[ct.TensorType(name="projected", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    actual = mlmodel.predict({"hidden_states": x.numpy()})["projected"]
    difference = np.abs(actual - reference)
    passed = bool(np.allclose(actual, reference, atol=args.atol, rtol=args.rtol))
    print(f"tensor: {projection_key(args.layer, args.projection)} {tuple(weight.shape)}")
    print(f"input: {tuple(x.shape)}; float32 CPU reference; Core ML float16 compute")
    print("compute units requested: CPU_AND_NE; actual operation placement: unknown")
    print(f"max absolute error: {difference.max():.6g}; mean absolute error: {difference.mean():.6g}")
    print(f"parity (atol={args.atol}, rtol={args.rtol}): {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
