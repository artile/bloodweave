"""Rank one room with Weave logits and a native Blood weighted graph solve."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np


SOLVER = Path(__file__).resolve().parent / "build" / "bloodweave"


def validate(items, criterion):
    if not isinstance(items, list) or not 2 <= len(items) <= 200:
        raise ValueError("expected a JSON array of 2–200 texts")
    if any(not isinstance(s, str) or not s.strip() for s in items):
        raise ValueError("each item must be a nonempty string")
    if not criterion.strip():
        raise ValueError("expected a ranking criterion")


def solve(logits, comparability):
    payload = {"logits": logits.tolist(), "comparability": comparability.tolist()}
    output = subprocess.check_output(
        [SOLVER], input=json.dumps(payload, allow_nan=False), text=True
    )
    scores = np.asarray(json.loads(output), dtype=float)
    if scores.shape != (len(logits),) or not np.isfinite(scores).all():
        raise ValueError("invalid Blood score vector")
    return scores


def rank(engine, items, criterion, mode):
    import torch
    from weave.packing import pack_relational_blocks

    # Read the raw head outputs as FedLock does. Converting calibrated float32
    # probabilities back to logits would lose strong preferences at saturation.
    room = pack_relational_blocks(
        engine.tokenizer,
        [{"mode": "order", "criterion": criterion, "items": items}],
        max_item_tokens=engine.max_item_tokens,
        pool_token_id=engine.pool_token_id,
    )
    if room.n_truncated_headers or room.n_truncated_items:
        raise ValueError("shorten the criterion or items: tokenization would truncate them")
    tokens = room.input_ids.shape[1]
    if tokens > 2048:
        raise ValueError(f"{tokens} tokens exceeds the 2048-token experiment limit")
    start = perf_counter()
    with torch.inference_mode():
        output = engine.model(
            room.to(engine.device),
            loop_steps=2 if mode == "deep" else 1,
            enable_latent_loop=False,
            enable_matrix_recycle=mode == "deep",
        )
    logits = output["order_logits"][0].float().cpu().numpy()
    comp = output["order_comparable_probs"][0].float().cpu().numpy()
    forward = perf_counter() - start
    scores = solve(logits, comp)
    return {
        "device": str(engine.device),
        "mode": mode,
        "tokens": tokens,
        "forward_seconds": forward,
        "logits": logits.tolist(),
        "comparability": comp.tolist(),
        "scores": scores.tolist(),
        "ranking": np.argsort(-scores, kind="stable").tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=Path, help="JSON array of short texts")
    parser.add_argument("--criterion", required=True)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--mode", default="fast", choices=["fast", "deep"])
    parser.add_argument("--weights", default=".weights")
    args = parser.parse_args()
    items = json.loads(args.items.read_text(encoding="utf-8"))
    validate(items, args.criterion)
    if not SOLVER.is_file():
        parser.error("build the native solver first: blood build -o build/bloodweave")

    import torch
    from runtime import load_model

    start = perf_counter()
    engine = load_model(args.weights, args.device)
    load = perf_counter() - start
    result = rank(engine, items, args.criterion, args.mode)
    result["load_seconds"] = load
    if args.device == "cuda":
        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
