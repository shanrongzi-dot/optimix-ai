"""Load test for the OptiMix /optimize endpoint (Day 15 final acceptance).

Three tiers, as planned:
  1. sequential: 10 requests, concurrency 1  -> median single latency
  2. concurrent: 50 requests, concurrency 10
  3. concurrent: 100 requests, concurrency 50

Each tier prints success rate, median / p95 / max latency and failure
reasons, then a Markdown table at the end that can be pasted into the
README as-is.

Usage (Codespace terminal, repo root, .venv active):
    python load_test.py --quick   # 3 sequential requests, sanity check
    python load_test.py           # full three tiers

Standard library only, so nothing to install.
"""

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_URL = "https://optimix-ai.duckdns.org/optimize"
FULL_TIERS = [(10, 1), (50, 10), (100, 50)]  # (total requests, concurrency)
QUICK_TIERS = [(3, 1)]


def one_request(url, budget, timeout):
    """POST one /optimize request. Return (ok, latency_seconds, error)."""
    body = json.dumps({"budget": budget}).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
        latency = time.perf_counter() - start
        if payload.get("success") and payload.get("allocation"):
            return True, latency, ""
        return False, latency, f"success=False: {payload}"
    except urllib.error.HTTPError as error:
        return False, time.perf_counter() - start, f"HTTP {error.code}"
    except Exception as error:  # timeout, connection reset, bad JSON, ...
        return False, time.perf_counter() - start, type(error).__name__


def percentile(values, pct):
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(pct / 100 * len(ordered))) - 1)
    return ordered[max(index, 0)]


def run_tier(url, budget, timeout, total, concurrency):
    print(f"\nTier: {total} requests, concurrency {concurrency} ...", flush=True)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(lambda _: one_request(url, budget, timeout), range(total))
        )
    wall = time.perf_counter() - start
    latencies = [latency for ok, latency, _ in results if ok]
    failures = [error for ok, _, error in results if not ok]
    summary = {
        "total": total,
        "concurrency": concurrency,
        "success": len(latencies),
        "rate": len(latencies) / total * 100,
        "median": statistics.median(latencies) if latencies else float("nan"),
        "p95": percentile(latencies, 95),
        "max": max(latencies) if latencies else float("nan"),
        "wall": wall,
        "failures": failures,
    }
    print(
        f"  success {summary['success']}/{total} ({summary['rate']:.0f}%) | "
        f"median {summary['median']:.2f}s | p95 {summary['p95']:.2f}s | "
        f"max {summary['max']:.2f}s | wall {wall:.1f}s"
    )
    if failures:
        counts = {}
        for error in failures:
            counts[error] = counts.get(error, 0) + 1
        print(f"  failures: {counts}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--budget", type=float, default=5.28)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument(
        "--quick", action="store_true", help="3 sequential requests only"
    )
    args = parser.parse_args()

    tiers = QUICK_TIERS if args.quick else FULL_TIERS
    print(f"Target: {args.url}  budget={args.budget}  timeout={args.timeout}s")
    summaries = [
        run_tier(args.url, args.budget, args.timeout, total, concurrency)
        for total, concurrency in tiers
    ]

    print("\nMarkdown table (paste into README / learning plan):\n")
    print("| Tier | Requests | Concurrency | Success | Median | p95 | Max |")
    print("|---|---|---|---|---|---|---|")
    names = ["Sequential", "Concurrent", "Concurrent"]
    for name, s in zip(names, summaries):
        print(
            f"| {name} | {s['total']} | {s['concurrency']} | "
            f"{s['success']}/{s['total']} ({s['rate']:.0f}%) | "
            f"{s['median']:.2f}s | {s['p95']:.2f}s | {s['max']:.2f}s |"
        )


if __name__ == "__main__":
    main()
