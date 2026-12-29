# Bloodweave

Rank a set of short texts under a plain-English rule. [Weave-8B](https://github.com/keltokhy/weave)
reads the whole set in PyTorch. A native [Blood](https://github.com/anomalyco/blood)
program turns its pairwise preferences into one score per item. The sample
ranks three synthetic policy statements by hawkishness.

## Run

With the environment, weights and binary set up as below:

```sh
.venv/bin/python rank.py policy.json --device cpu \
  --criterion "A favors tighter monetary policy than B"
```

`ranking` contains zero-based input indices, highest first: `[1, 2, 0]` means
raise, hold, cut. The JSON also contains raw order logits, comparability,
centered scores in input order and timings. Use `--mode deep` for graph
recycling. Supply a JSON array of 2–200 nonempty strings. The CLI rejects
truncation and caps the packed room at 2,048 tokens. Larger rooms can still
exhaust memory, especially on the GPU.

| `--device` | Weave execution |
| --- | --- |
| `cpu` | CPU, memory-mapped BF16 backbone and FP32 relational heads |
| `cuda` | NVIDIA GPU; FP32 projections streamed from host memory |
| `mps` | Apple GPU; FP32 projections streamed through Metal |
| `cpu+ane` | Apple CPU with layer 0's attention query projection delegated to Core ML (`CPU_AND_NE`) |

GPU runs gather the requested token embeddings on CPU and keep small layers
and heads on the accelerator. Streaming trades transfer time for lower device
memory. The Blood solve always runs on CPU. `cpu+ane` reports the preferred
device from the compute plan; Instruments can show actual hardware execution.
It compiles for the input shape each time.

## Set up

Install [Blood 0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26),
Clang 16+ and `uv`. Run from the checkout:

```sh
export PATH="$HOME/.blood/bin:$PATH"
mkdir -p build
blood build -o build/bloodweave
uv venv --python 3.12
```

On the GTX 1080 host install Pascal-compatible PyTorch first. Skip this
command on macOS.

```sh
uv pip install 'torch==2.7.1+cu118' --index https://download.pytorch.org/whl/cu118
```

On both platforms:

```sh
uv pip install -r requirements.txt
```

Download the [merged checkpoint](https://huggingface.co/eltokh7/weave-8b-v0.1)
once (~15.3 GB). The manifest selects only the single backbone file, avoiding
a second copy in shards. `--weights` accepts another checkpoint directory.

```sh
(
  set -e
  revision=9130527e6712e0f2d9f20e837f8f86e7a146d73c
  base="https://huggingface.co/eltokh7/weave-8b-v0.1/resolve/$revision"
  mkdir -p .weights/backbone
  while read -r hash file; do
    if [ ! -f ".weights/$file" ]; then
      curl -fL --retry 3 -C - "$base/$file" -o ".weights/$file.part"
      echo "$hash  .weights/$file.part" | shasum -a 256 -c -
      mv ".weights/$file.part" ".weights/$file"
    fi
  done < weights.sha256
  manifest="$PWD/weights.sha256"
  cd .weights
  shasum -a 256 -c "$manifest"
)
```

## Use the other verbs

`load_model` returns the upstream Weave interface. It requires a local merged
checkpoint. Use one call at a time and leave device placement to the loader.

```python
from runtime import load_model

w = load_model(".weights", "cuda")
r = w.same(["Acme Inc.", "Acme Incorporated", "Blue Ocean Ltd."],
           "The same legal entity")
print(r.matrix)
```

See [smoke.py](smoke.py) for `same`, `link`, `order`, `edge` and `stance`.
These methods use upstream decoding. `rank.py` uses the
[FedLock](https://github.com/keltokhy/fedlock-weave/blob/af9d697683ab5f9468ca79cb4684d58ea3ececb3/src/fedlock_weave/tournament.py)
weighting rule for **one complete room**. No speech windowing, repeated
tournaments or historical index normalization is applied.

For each `i < j`, Blood fits `score[i] - score[j]` to `logits[i][j]`,
with weight `max(0.03, comparability[i][j]²)`. It solves the anchored graph
Laplacian and subtracts the mean. Keeping logits avoids loss of precision
near probability 0 or 1. As in [ILK](https://github.com/subtleGradient/ilk-lang),
an independent numerical reference checks the native implementation.

## Verify

```sh
blood check
blood lint
blood test --engine native
.venv/bin/python -m unittest
# Full model, explicit device:
.venv/bin/python smoke.py cpu
# Apple Silicon projection comparison against FP32:
.venv/bin/python cake_ane.py --tokens 42
```

The fast tests include an independently constructed NumPy least-squares
problem up to 200 items and a tiny local checkpoint. The full smoke test
checks matrix shapes and probability invariants. Timings and hardware
evidence are in [the experiment log](RESULTS.md).

## Attribution

Weave-8B v0.1 code and checkpoint © 2026 Khaled Eltokhy,
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The checkpoint builds on Qwen/Qwen3-Embedding-8B. `runtime.py` adapts the
Weave loader for local BF16 storage, the checkpoint's RoPE configuration
and streamed projections. Keep use noncommercial unless separately licensed.
Model files and hardware traces stay out of Git.
