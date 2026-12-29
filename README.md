# Bloodweave

Run [Weave-8B](https://github.com/keltokhy/weave) locally in
[Blood](https://github.com/anomalyco/blood). Give Bloodweave a list of texts
and a plain-English rule. It can rank the list, match two sets, or estimate
how each pair of texts relates.

[Watch **Two pixels**](https://raw.githubusercontent.com/subtleGradient/bloodweave/main/film/bloodweave.mp4)
· 32 seconds · [How the film was made in Blood](film/README.md)

**Noncommercial use only.** Bloodweave is an independent port distributed
under [CC BY-NC 4.0](#license-and-attribution). Model weights are downloaded
separately.

**Try it without downloading weights:** open [demos/index.html](demos/index.html)
in a browser from your checkout. The eight interactive experiments replay
[recorded model runs](demos/runs.js). Start with **Panic vs. harm** to see
which support ticket goes from first to last. [More demo ideas](DEMOS.md).

## Run

After [setup](#set-up), run from the repository root:

```sh
build/bloodweave policy.json --device cpu \
  --criterion "A favors tighter monetary policy than B"
```

`ranking` contains zero-based input indices, highest first: `[1, 2, 0]` means
raise, hold, cut. The JSON also contains raw order logits, comparability,
probabilities, centered scores in input order and timings. The default is
`--verb order --mode fast --device cpu`. Use `--mode deep` for a second
pass through layers 16–35 with feedback from the first pair graph.

Input is one JSON array of 2–200 nonempty strings. The packed input must fit
in 2,048 tokens, including a header of at most 512 tokens. Oversized inputs
fail instead of being truncated. The byte-level tokenizer approximates some
Unicode and whitespace boundaries and does not normalize text to NFC.

| `--device` | Weave execution |
| --- | --- |
| `cpu` | OpenBLAS on Linux or Accelerate on macOS |
| `cuda` | NVIDIA GPU via the CUDA driver and cuBLAS |
| `metal` (alias `mps`) | Apple GPU via a Metal compute kernel |
| `cpu+ane` | Apple CPU with layer 0’s query projection delegated to Core ML |

Blood maps the BF16 backbone, gathers embeddings, and runs attention,
normalization, the relational heads and the graph solver on CPU. Native
C and Objective-C bridges handle matrix projections. Both GPU paths stream
BF16 weights one projection at a time, so the entire checkpoint need not
fit in GPU memory. `cpu+ane` compiles one projection for the current input
shape. Core ML chooses between CPU and Neural Engine for that projection.

## Set up

Install [Blood 0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26)
and Clang 16+. Linux also needs the OpenBLAS library and CBLAS headers.
On macOS, install the Xcode command-line tools for the Apple frameworks.
Run from the checkout:

```sh
export PATH="$HOME/.blood/bin:$PATH"
mkdir -p build
blood build --release -o build/bloodweave
build/bloodweave --help
```

For **CUDA only**, install an NVIDIA driver and make a compatible cuBLAS
shared library available. On the Linux x86-64 GTX 1080 host we used the
CUDA 11.8 redistributable. If cuBLAS is already on the library path, skip
this download.

```sh
(
  set -e
  mkdir -p .cuda
  url=https://developer.download.nvidia.com/compute/cuda/redist/libcublas/linux-x86_64
  curl -fL --retry 3 "$url/libcublas-linux-x86_64-11.11.3.6-archive.tar.xz" -o .cuda/blas.tar.xz
  echo '045e6455c9f8789b1c7ced19957c7904d23c221f4d1d75bb574a2c856aebae98  .cuda/blas.tar.xz' | sha256sum -c -
  tar -xJf .cuda/blas.tar.xz --strip-components=2 -C .cuda --wildcards '*/lib/libcublas*.so*'
)
export LD_LIBRARY_PATH="$PWD/.cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Download the [merged checkpoint](https://huggingface.co/eltokh7/weave-8b-v0.1)
once (~15.3 GB). The manifest selects only the single backbone file, avoiding
a second copy in shards. `--weights DIR` points to another copy of this
exact revision. Bloodweave checks the tensor layouts on load; verify all
file contents with the manifest below.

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

```sh
printf '%s\n' '["Acme Inc.","Blue Ocean Ltd.","Blue Ocean","Acme Incorporated"]' > build/names.json
build/bloodweave build/names.json --verb same --criterion 'The same legal entity'
build/bloodweave build/names.json --verb link --left 2 --criterion 'The same firm'
build/bloodweave policy.json --verb stance --criterion 'A supports or opposes B on rates'
printf '%s\n' '["The glass broke.","I dropped the glass."]' > build/events.json
build/bloodweave build/events.json --verb edge --mode deep --criterion 'A directly caused B'
```

Read `probabilities` by row. `same` is symmetric; `edge` is directional
from row to column. `stance` stores three consecutive values per column:
support, opposition, neither. `link --left N` matches the first N strings
against the rest with one-to-one constraints. It returns a rectangular
matrix and `unmatched` probabilities in input order. This implementation
handles a single set without labeled example pairs.

## How ranking works

`order` uses the
[FedLock](https://github.com/keltokhy/fedlock-weave/tree/af9d697683ab5f9468ca79cb4684d58ea3ececb3)
weighting rule for **one complete room**. No speech windowing, repeated
tournaments or historical index normalization is applied.

For each `i < j`, Blood fits `score[i] - score[j]` to `logits[i][j]`,
with weight `max(0.03, comparability[i][j]²)`. It solves the anchored graph
Laplacian and subtracts the mean. Keeping logits avoids loss of precision
near probability 0 or 1. To run just the solver, supply both square matrices
on stdin with no command-line arguments:

```sh
echo '{"logits":[[0,2],[-2,0]],"comparability":[[0,1],[1,0]]}' | build/bloodweave
```

## Verify

```sh
blood check
blood lint
blood test --engine native
# With the checkpoint, exercise all five verbs. Change cpu to select a device.
BLOOD_NO_VERDICT_CACHE=1 BLOODWEAVE_TEST_DEVICE=cpu \
  blood test --release --engine native --tag checkpoint --show-output

# Recompute the ten runs in demos/cases.json and refresh the offline viewer.
build/bloodweave --demos cpu > build/runs.js && cp build/runs.js demos/runs.js
```

The checkpoint test compares fast and deep order scores with saved
references, plus matrix shapes and probability invariants for all five verbs.
See [the experiment log](RESULTS.md) for hardware measurements and limits.

## License and attribution

Bloodweave © 2026 Thomas Aylott. Unless otherwise noted, the code,
documentation and demos are licensed under [Creative Commons
Attribution-NonCommercial 4.0 International](LICENSE) (CC BY-NC 4.0).
You may share and adapt them for noncommercial purposes with attribution,
a link to the license and an indication of changes. Provided without warranty.

- [Weave-8B v0.1](https://github.com/keltokhy/weave/tree/e7641e6f7e81b41a5805a0d3adcae4a212c9694b)
  © 2026 Khaled Eltokhy. Bloodweave ports the model to Blood and adapts
  execution for mapped BF16 weights and streamed projections.
  [Weave's license](https://github.com/keltokhy/weave/blob/e7641e6f7e81b41a5805a0d3adcae4a212c9694b/LICENSE)
  covers both the code and the separately downloaded checkpoint.
- [FedLock](https://github.com/keltokhy/fedlock-weave/tree/af9d697683ab5f9468ca79cb4684d58ea3ececb3)
  © 2026 Khaled El-Tokhy. Bloodweave adapts its weighting rule to rank
  one set of texts. [FedLock's license](https://github.com/keltokhy/fedlock-weave/blob/af9d697683ab5f9468ca79cb4684d58ea3ececb3/LICENSE)
  and Weave's are both [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  Commercial use requires separate permission from the relevant rights holders.
- The checkpoint builds on [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B)
  ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)). No weights
  or hardware traces are redistributed here.
- [Inter](https://github.com/rsms/inter) © 2016 The Inter Project Authors
  is distributed under the [SIL Open Font License 1.1](demos/Inter-LICENSE.txt).
