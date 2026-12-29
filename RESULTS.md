# Weave-8B hardware experiments

The reference task is `policy.json`, criterion `A favors tighter monetary
policy than B`. The 42-token room produces three pairwise comparisons.
The expected order is raise > hold > cut, or `[1, 2, 0]`. Each timed run
starts a Python process. `forward_seconds` includes the model, streaming,
and copying logits and comparability to the host. It excludes model
construction, tokenization, Core ML conversion, and Blood scoring. A cold
file cache can put most checkpoint I/O inside the forward time.

## Correctness checks

- Checkpoint: `eltokh7/weave-8b-v0.1`, revision
  `9130527e6712e0f2d9f20e837f8f86e7a146d73c`. All nine files verified
  against `weights.sha256` on both machines.
- Blood 0.0.26 on x86-64 Linux (Clang 22.1.8) and arm64 macOS (Apple Clang
  21). The compiled solver agrees with NumPy weighted least squares on
  seeded rooms of size 2, 3, 19 and 200 (`atol=1e-7`, `rtol=1e-7`).
- The Core ML experiment compares the real 4096 × 4096 layer-0 query
  projection with PyTorch FP32. On the M4, a seeded `[1,42,4096]` input
  yielded mean absolute error 0.000443 and maximum 0.00476. The Core ML
  compute plan selected `MLNeuralEngineComputeDevice` for the 1×1 convolution.
  The separate 64-token projection trace showed an `AneInference Prediction`
  interval of 850 µs. Core ML Tools 9.0 warns that its last tested PyTorch
  release is 2.7.0; this experiment used 2.7.1.

## Hardware trace recipe

On Apple Silicon with Xcode, use a fresh trace path. The trace can contain
machine metadata; keep it in the ignored `build` directory.

```sh
xcrun xctrace record --template "Core AI" --instrument "Neural Engine" \
  --output build/hybrid.trace --target-stdout - \
  --launch -- "$PWD/.venv/bin/python" "$PWD/rank.py" "$PWD/policy.json" \
  --weights "$PWD/.weights" --device cpu+ane \
  --criterion "A favors tighter monetary policy than B"
xcrun xctrace export --input build/hybrid.trace \
  --xpath '/trace-toc/run/data/table[@schema="ane-hw-intervals"]'
```

Look for a **Prediction** interval for the compiled model. Compile and load
events alone do not establish hardware inference.

## Thing Golf

Decisions scored as named changes with equal axis weights. These are local
comparisons, not a score for the entire repository.

| Change | Safety | Burden | Chaos | Trust | Control | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Remove runtime rewriting of Weave attention after Pascal passed with upstream kernels | 0 | −2 | −1 | 0 | 0 | −3 |
| Replace parameter-swapping hooks with local FP32 linear operands | 0 | 0 | −1 | −1 | 0 | −2 |
| Add the opt-in Core ML projection adapter | 0 | +2 | 0 | 0 | +1 | +3 |

The last cost buys a testable Neural Engine path. It stays optional, uses
public APIs and restores the original projection on exit.
