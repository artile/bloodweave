# Native Weave-8B measurements

`policy.json` contains three fictional statements. With the criterion
`A favors tighter monetary policy than B`, all five paths returned
**raise > hold > cut** (`[1, 2, 0]`) from the same 42 tokens.

| Host | Device | Fast forward | Deep forward |
| --- | --- | ---: | ---: |
| Tosh · i7-7700K, 32 GiB | OpenBLAS, `OMP_NUM_THREADS=4` | 13.91 s | 22.49 s |
| Tosh · GTX 1080, 8 GiB | CUDA, cuBLAS 11 | 2.90 s | 4.24 s |
| Cake · M4, 24 GiB | Accelerate | 3.64 s | 7.03 s |
| Cake · M4 | Metal | 7.58 s | — |
| Cake · M4 | CPU + Core ML query projection | 3.95 s | — |

Individual observations from release builds of Blood 0.0.26. Tosh used
Clang 22.1.8; Cake used Apple Clang 21. `forward_seconds` includes mapped
weight reads, projection transfers, model execution and any Core ML compilation.
It excludes tokenization, loading the relational weights, the ranking solve and
JSON encoding. Cake's weights live on an external drive. One cold CPU pass
took 42 s. The table uses warm runs; it is not a throughput benchmark.

The earlier implementation at `3cf23e3` took 7.12 s on Tosh CPU, 2.11 s on
CUDA, 4.31 s on Cake CPU and 7.08 s on the Apple GPU for fast order.
Its hybrid run took 4.64 s plus 0.61 s for conversion. The native port
improved the observed Cake CPU time. Tosh CPU and both GPU paths remain
slower on this workload. See that revision for the original experiments.

## Verification

- Verified the nine files listed in `weights.sha256` on both hosts. The
  loader checks the pinned file sizes and tensor header digests on each run.
- All 40 native tests passed on both hosts. The optional checkpoint test
  exercised all five verbs on Tosh CPU, Tosh CUDA and Cake CPU. It checks
  fast and deep order scores against saved references, matrix dimensions,
  probability bounds and selected normalization constraints.
- Tosh CUDA fast scores were `[-2.023115, 2.552892, -0.529777]`. Each was
  within 0.000003 of the original CUDA reference. The largest difference
  between Cake hybrid and Cake CPU fast scores was 0.000401.
- The [demo recordings](demos/runs.js) include the actual prompts and
  probability matrices for ten CUDA runs. The apartment, timeline and
  blackout cases show errors or weak predictions. Matching the policy
  ranking does not establish general agreement with upstream.

## Neural Engine trace

Cake's `build/native.trace` recorded a **1.1055 ms Neural Engine Prediction**
1.244 s into a hybrid run, following a cached load. The trace attaches to a
shell that replaces itself with the binary after recording starts. The
hardware interval is evidence of activity during the run; the exported row
does not identify the model. Only the first 4096 × 4096 query projection is
submitted to Core ML. The earlier experiment at `3cf23e3` separately recorded
a model-identified 1.016 ms prediction.

On Cake, launching directly under Instruments prevented access to the external
drive. To reproduce with Xcode installed, use a new trace path and run in Bash:

```sh
key=org.bloodweave.trace.$$
(notifyutil -q -1 "$key" && exec build/bloodweave policy.json \
  --criterion 'A favors tighter monetary policy than B' --device cpu+ane) &
pid=$!
xcrun xctrace record --template 'Core AI' --instrument 'Neural Engine' \
  --time-limit 12s --notify-tracing-started "$key" --attach "$pid" \
  --output build/native.trace
wait "$pid"
xcrun xctrace export --input build/native.trace \
  --xpath '/trace-toc/run/data/table[@schema="ane-hw-intervals"]'
```

## Thing Golf

Local change scores, equally weighted. Positive numbers represent added cost.

| Change | Safety | Burden | Chaos | Trust | Control | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Replace the external runtime with a pinned native model port | 0 | −2 | −1 | +1 | 0 | −2 |
| Check the header layout before accessing specialized tensors | −1 | 0 | 0 | −1 | 0 | −2 |
| Keep one optional Core ML projection | 0 | +2 | 0 | 0 | +1 | +3 |
| Replay measured demo outputs locally, exposing all pair scores | 0 | −1 | 0 | −1 | 0 | −2 |

The main new correctness risk is keeping the model port aligned with upstream.
The recorded order fixture and explicit checkpoint tests cover part of it.
