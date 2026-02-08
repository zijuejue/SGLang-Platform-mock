#!/usr/bin/env python3
import argparse
import random
import statistics
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class RequestResult:
    latency_ms: float
    cache_hit: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate KV cache sharing and measure inference latency."
    )
    parser.add_argument("--requests", type=int, default=20, help="Number of requests.")
    parser.add_argument(
        "--shared-ratio",
        type=float,
        default=0.5,
        help="Ratio of requests that share a prefix (0.0-1.0).",
    )
    share_group = parser.add_mutually_exclusive_group()
    share_group.add_argument(
        "--share-enabled",
        action="store_true",
        help="Enable KV cache sharing.",
    )
    share_group.add_argument(
        "--share-disabled",
        action="store_true",
        help="Disable KV cache sharing.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--prefill-ms", type=float, default=45.0, help="Base prefill cost (ms)."
    )
    parser.add_argument(
        "--cache-hit-ms",
        type=float,
        default=8.0,
        help="Prefill cost when cache is shared (ms).",
    )
    parser.add_argument(
        "--decode-ms", type=float, default=10.0, help="Decode cost (ms)."
    )
    return parser.parse_args()


def generate_prompts(num_requests: int, shared_ratio: float) -> List[str]:
    shared_count = int(num_requests * shared_ratio)
    unique_count = num_requests - shared_count
    shared_prefix = "Shared system prompt: You are a helpful assistant."
    prompts = [
        f"{shared_prefix} User question {i}." for i in range(shared_count)
    ] + [f"Unique prompt {i}." for i in range(unique_count)]
    random.shuffle(prompts)
    return prompts


def simulate_inference(
    prompt: str,
    cache: Dict[str, bool],
    share_enabled: bool,
    prefill_ms: float,
    cache_hit_ms: float,
    decode_ms: float,
) -> RequestResult:
    prefix_key = prompt.split(".")[0]
    cache_hit = share_enabled and cache.get(prefix_key, False)
    latency_ms = cache_hit_ms if cache_hit else prefill_ms
    latency_ms += decode_ms

    start = time.perf_counter()
    time.sleep(latency_ms / 1000.0)
    end = time.perf_counter()

    cache[prefix_key] = True

    return RequestResult(latency_ms=(end - start) * 1000.0, cache_hit=cache_hit)


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    values_sorted = sorted(values)
    idx = int(round((pct / 100.0) * (len(values_sorted) - 1)))
    return values_sorted[idx]


def run_simulation(args: argparse.Namespace) -> Tuple[List[RequestResult], float]:
    random.seed(args.seed)
    prompts = generate_prompts(args.requests, args.shared_ratio)
    cache: Dict[str, bool] = {}
    results = []
    cache_hits = 0

    share_enabled = True
    if args.share_disabled:
        share_enabled = False
    if args.share_enabled:
        share_enabled = True

    for prompt in prompts:
        result = simulate_inference(
            prompt,
            cache,
            share_enabled,
            args.prefill_ms,
            args.cache_hit_ms,
            args.decode_ms,
        )
        results.append(result)
        if result.cache_hit:
            cache_hits += 1

    hit_rate = cache_hits / args.requests if args.requests else 0.0
    return results, hit_rate


def main() -> None:
    args = parse_args()
    results, hit_rate = run_simulation(args)

    latencies = [r.latency_ms for r in results]
    avg = statistics.mean(latencies) if latencies else 0.0
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)

    share_mode = "ENABLED"
    if args.share_disabled:
        share_mode = "DISABLED"

    print(f"KV cache sharing: {share_mode}")
    print(f"Requests: {args.requests} | Shared ratio: {args.shared_ratio:.2f}")
    print(f"Hit rate: {hit_rate:.2f}")
    print(f"Latency(ms): avg={avg:.1f} p50={p50:.1f} p95={p95:.1f}")


if __name__ == "__main__":
    main()
