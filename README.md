# KV Cache Sharing Exploration Platform (SGLang-inspired)

This repository provides a minimal, reproducible scaffold for **observing KV cache sharing** being **triggered or not triggered** and the resulting **inference speed differences**. It is intentionally lightweight so you can adapt it to SGLang deployments while keeping an easy local workflow for experimentation.

## Why this exists
SGLang supports KV cache sharing across requests (e.g., in prefix reuse or prompt reuse scenarios). To validate the effect, you often need:

- A **repeatable workload** (some prompts share prefixes, others do not).
- A **simple measurement harness** that logs per-request latency.
- A way to compare **sharing enabled vs disabled** with identical workloads.

This repo gives you a starting point to do exactly that.

---

## Quick start (local simulation)
> This simulates an inference server by sleeping to represent prefill/decode cost. It lets you observe speedup when cache sharing is triggered, without needing a full model stack.

```bash
python kv_cache_platform.py \
  --requests 30 \
  --shared-ratio 0.6 \
  --share-enabled
```

Then run the same workload with sharing disabled:

```bash
python kv_cache_platform.py \
  --requests 30 \
  --shared-ratio 0.6 \
  --share-disabled
```

Compare the **average latency** and **P50/P95** output to see how sharing changes performance.

---

## How this maps to SGLang
This scaffold mimics three stages you can map to real SGLang signals:

1. **Prefill (prompt processing)** — expensive if the prefix is new.
2. **Cache hit** — cheap if the prefix already exists (sharing triggered).
3. **Decode** — per-token generation cost.

In SGLang, you would:

- Make **repeat requests** with shared prefixes (e.g., same system prompt).
- Inspect SGLang **server logs** for cache hit / reuse messages.
- Compare latencies across repeated vs unique prefixes.

---

## Next steps for a real SGLang deployment
Once this simulation is familiar, connect it to a real SGLang server:

1. Start SGLang server with KV cache sharing enabled.
2. Replace the simulated latency with real HTTP calls and timestamps.
3. Keep the same workload generator to measure **sharing hit rate** and **latency distribution**.

The `kv_cache_platform.py` file is structured so that you can swap out the `simulate_inference()` function for real SGLang calls.

---

## Usage

```bash
python kv_cache_platform.py --help
```

## How to run (step-by-step)

1. **Run with sharing enabled** to see cache hits and lower latency:

   ```bash
   python kv_cache_platform.py --requests 10 --shared-ratio 0.6 --share-enabled
   ```

2. **Run with sharing disabled** to compare the same workload without reuse:

   ```bash
   python kv_cache_platform.py --requests 10 --shared-ratio 0.6 --share-disabled
   ```

3. **Interpret the output**:

   - `Hit rate` shows how often a shared prefix reused the cache.
   - `Latency(ms)` shows average and percentile latency; sharing enabled should be lower.

## Tips for experimenting

- Increase `--requests` for a smoother latency distribution.
- Adjust `--shared-ratio` to control how many requests share a prefix.
- Tune `--prefill-ms`, `--cache-hit-ms`, and `--decode-ms` to mimic different models or hardware.

Example output (simulated):

```
KV cache sharing: ENABLED
Requests: 30 | Shared ratio: 0.60
Hit rate: 0.57
Latency(ms): avg=48.3 p50=44.9 p95=73.1
```

---

## File overview

- `kv_cache_platform.py` — workload generator + latency metrics
- `README.md` — usage and SGLang mapping
