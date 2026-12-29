# Weave-8B hardware experiments

The reference task is `policy.json`, criterion `A favors tighter monetary
policy than B`. The 42-token room produces three pairwise comparisons.
The expected order is raise > hold > cut, or `[1, 2, 0]`. Each timed run
starts a Python process. `forward_seconds` includes the model, streaming,
and copying logits and comparability to the host. It excludes model
construction, tokenization, Core ML conversion, and Blood scoring. A cold
file cache can put most checkpoint I/O inside the forward time.

## Tosh · i7-7700K, 32 GiB RAM, GTX 1080 8 GiB

Linux, PyTorch 2.7.1+cu118, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`.
All rows returned `[1, 2, 0]`. These are individual observations, not
throughput estimates. The CPU time ranged from 7.12 to 12.35 s across runs.

| Device / mode | Load (s) | Forward (s) | Peak PyTorch CUDA allocation |
| --- | ---: | ---: | ---: |
| CPU fast | 2.71 | 7.12 | — |
| CUDA fast, blocking transfer | 2.72 | 6.84 | 310 MiB |
| CUDA fast, final | 2.61 | 2.11 | 404 MiB |
| CUDA deep, blocking transfer | 2.70 | 10.84 | 311 MiB |
| CUDA deep, final | 2.70 | 3.00 | 405 MiB |

The initial GPU implementation copied the entire embedding table, peaking at
2,593,488,384 bytes. Gathering only the selected rows on CPU brought that
down to 325,141,504 bytes. Nonblocking transfers let PyTorch send BF16 and
expand the weights to FP32 on the GPU. This used about 94 MiB more temporary
space and reduced the observed fast time by 3.24×. Both modes reproduced
their blocking counterparts' logits, comparability, scores and ranking
exactly. The fast CPU and GPU scores differed by at most 0.0054. Allocation
figures exclude the CUDA context, driver and other processes.

`smoke.py` passed all five verbs on CPU and CUDA, including deep `edge`.
For fast and deep CUDA runs, sigmoid of the CLI's raw logits agreed with the
public Weave `order()` probability matrix within 3×10⁻⁸. The CLI uses the
same zero comparability diagonal as `order()`; the solve ignores self-pairs.

## Cake · M4, 24 GiB unified memory

macOS 27.0.1, PyTorch 2.7.1. The checkpoint lives on an external USB drive.
The first CPU pass took 246 s while paging in the weights. Later passes
benefit from cached pages. A cold-vs-warm comparison would mostly measure
storage effects.

During a full 42-token `cpu+ane` run, Instruments captured a **1.016 ms**
`AneInference Prediction` for the same model identifier as the preceding
load event. Its timestamp was 1.975467 s into the trace. The profiled
forward took 4.73 s, plus 0.68 s of Core ML conversion. This measures
the first query projection on the Neural Engine. The CPU handled the
remaining model and Blood solve. The ranking matched CPU and the maximum
absolute score difference was 0.0035.

## Correctness checks

- Checkpoint: `eltokh7/weave-8b-v0.1`, revision
  `9130527e6712e0f2d9f20e837f8f86e7a146d73c`. All nine files verified
  against `weights.sha256` on both machines.
- Blood 0.0.26 on x86-64 Linux (Clang 22.1.8) and arm64 macOS (Apple Clang
  21). The compiled solver agrees with NumPy weighted least squares on
  seeded rooms of size 2, 3, 19 and 200 (`atol=1e-7`, `rtol=1e-7`).
  Both builds also produced identical scores for the same 200-item random
  graph (seed 20261229).
- The Core ML experiment compares the real 4096 × 4096 layer-0 query
  projection with PyTorch FP32. On the M4, a seeded `[1,42,4096]` input
  yielded mean absolute error 0.000443 and maximum 0.00476. The Core ML
  compute plan selected `MLNeuralEngineComputeDevice` for the 1×1 convolution.
  The separate 64-token projection trace showed an `AneInference Prediction`
  interval of 850 µs. Core ML Tools 9.0 warns that its last tested PyTorch
  release is 2.7.0; this experiment used 2.7.1.

## Hardware trace recipe

On Apple Silicon with Xcode, use a fresh trace path. The trace can contain
machine metadata; keep it in the ignored `build` directory. On Cake an
Instruments-launched process could not read the external volume. Attach to
the running Python process from the same shell instead:

```sh
.venv/bin/python - <<'PY'
import json, os, subprocess
with subprocess.Popen([
    "xcrun", "xctrace", "record", "--template", "Core AI",
    "--instrument", "Neural Engine", "--output", "build/forward.trace",
    "--time-limit", "30s", "--attach", str(os.getpid())
]) as trace:
    from runtime import load_model
    from rank import rank
    model = load_model(".weights", "cpu")
    print(rank(model, json.load(open("policy.json")),
               "A favors tighter monetary policy than B", "fast", hybrid=True))
PY
xcrun xctrace export --input build/forward.trace \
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
