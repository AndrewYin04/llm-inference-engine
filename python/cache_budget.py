"""Logical KV capacity accounting for the supported fixed-slot BF16 engine.

This is arithmetic over context lengths, not a GPU memory/traffic profiler.
"""
import argparse
import hashlib
import json
from pathlib import Path

SLOTS = 16
TOKENS = 2048
LAYERS = 16
KV_HEADS = 8
HEAD_DIM = 64
ELEMENT_BYTES = 2
BYTES_PER_TOKEN = LAYERS * 2 * KV_HEADS * HEAD_DIM * ELEMENT_BYTES


def budget(lengths, page_tokens=16):
    if not lengths or len(lengths) > SLOTS:
        raise ValueError("supply 1..16 active context lengths")
    if any(type(n) is not int or not 1 <= n <= TOKENS for n in lengths):
        raise ValueError("context lengths must be integers in 1..2048")
    if type(page_tokens) is not int or not 1 <= page_tokens <= TOKENS:
        raise ValueError("page size must be an integer in 1..2048")
    reserved = SLOTS * TOKENS * BYTES_PER_TOKEN
    active_reserved = len(lengths) * TOKENS * BYTES_PER_TOKEN
    live = sum(lengths) * BYTES_PER_TOKEN
    paged = sum((n + page_tokens - 1) // page_tokens * page_tokens for n in lengths) * BYTES_PER_TOKEN
    return {
        "context_lengths": lengths,
        "active_slots": len(lengths),
        "bytes_per_cached_token_all_layers": BYTES_PER_TOKEN,
        "fixed_reserved_bytes": reserved,
        "logical_live_bytes": live,
        "live_fraction_of_fixed": live / reserved,
        "unused_active_slot_bytes": active_reserved - live,
        "inactive_slot_bytes": reserved - active_reserved,
        "hypothetical_page_tokens": page_tokens,
        "hypothetical_assigned_page_bytes": paged,
        "hypothetical_page_tail_bytes": paged - live,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fixture", type=Path, help="attention_demo JSON with context_lengths")
    inputs.add_argument("--lengths", type=int, nargs="+", help="currently cached tokens per active slot")
    parser.add_argument("--page-tokens", type=int, default=16)
    args = parser.parse_args()
    try:
        if args.fixture:
            raw = args.fixture.read_bytes()
            fixture = json.loads(raw)
            if fixture.get("status") != "passed":
                raise ValueError("fixture must have passed status")
            cases = fixture["cases"]
            if not cases or any(c.get("status") != "passed" for c in cases):
                raise ValueError("all fixture cases must have passed status")
            source = {"path": args.fixture.as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}
        else:
            cases = [{"case": "supplied-lengths", "context_lengths": args.lengths}]
            source = {"kind": "user-supplied context lengths"}
        result = {
            "scope": "logical KV capacity accounting; no GPU execution or measured memory traffic",
            "source": source,
            "assumptions": [
                "16 slots, 2048 tokens/slot, 16 layers, 8 KV heads, head dimension 64, BF16",
                "Live bytes count useful prefixes across all layers, not stale physical contents after release.",
                "Page figures model assigned payload only: exclude tables, allocator overhead and preallocated pool.",
                "No paging implementation, speedup, increased admission limit or actual allocation reduction is claimed.",
            ],
            "cases": [{"case": c["case"], **budget(c["context_lengths"], args.page_tokens)} for c in cases],
        }
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
