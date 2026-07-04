#!/usr/bin/env python3
"""Summarize trajectory viewer sessions and token records."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import statistics
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class SessionSummary:
    session_id: str
    listed_turns: int
    detail_turns: int
    input_sum: int
    output_sum: int
    input_min_record: int | None
    input_max_record: int | None
    output_min_record: int | None
    output_max_record: int | None
    ok: bool
    error: str | None = None


def get_json(url: str, timeout: float) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_session(server: str, session: dict[str, Any], timeout: float, retries: int) -> SessionSummary:
    sid = session["session_id"]
    listed_turns = int(session.get("record_count") or 0)
    fields = "prompt_tokens,completion_tokens,total_tokens,start_time,error"
    url = f"{server.rstrip('/')}/trajectories/{urllib.parse.quote(sid, safe='')}?limit=10000&fields={urllib.parse.quote(fields)}"
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            data = get_json(url, timeout)
            records = data.get("records") or []
            inputs: list[int] = []
            outputs: list[int] = []
            for rec in records:
                p = rec.get("prompt_tokens")
                c = rec.get("completion_tokens")
                if p is not None:
                    inputs.append(int(p))
                if c is not None:
                    outputs.append(int(c))
            return SessionSummary(
                session_id=sid,
                listed_turns=listed_turns,
                detail_turns=len(records),
                input_sum=sum(inputs),
                output_sum=sum(outputs),
                input_min_record=min(inputs) if inputs else None,
                input_max_record=max(inputs) if inputs else None,
                output_min_record=min(outputs) if outputs else None,
                output_max_record=max(outputs) if outputs else None,
                ok=True,
            )
        except Exception as exc:  # noqa: BLE001 - diagnostic script
            last_error = repr(exc)
            if attempt < retries:
                time.sleep(0.2 * (attempt + 1))
    return SessionSummary(
        session_id=sid,
        listed_turns=listed_turns,
        detail_turns=0,
        input_sum=0,
        output_sum=0,
        input_min_record=None,
        input_max_record=None,
        output_min_record=None,
        output_max_record=None,
        ok=False,
        error=last_error,
    )


def basic(values: list[int | float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--output")
    args = parser.parse_args()

    server = args.server.rstrip("/")
    list_url = f"{server}/trajectories?run_id={urllib.parse.quote(args.run_id, safe='')}"
    data = get_json(list_url, args.timeout)
    sessions = data.get("trajectories") or []
    rng = random.Random(args.seed)
    sample_sessions = rng.sample(sessions, min(args.sample_size, len(sessions)))

    sample_ids = {s["session_id"] for s in sample_sessions}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        summaries = list(pool.map(lambda s: fetch_session(server, s, args.timeout, args.retries), sessions))

    sample_summaries = [s for s in summaries if s.session_id in sample_ids]
    with_details = [s for s in summaries if s.ok and s.detail_turns > 0]
    sample_with_details = [s for s in sample_summaries if s.ok and s.detail_turns > 0]

    all_record_inputs: list[int] = []
    all_record_outputs: list[int] = []
    for s in with_details:
        if s.input_min_record is not None and s.input_max_record is not None:
            all_record_inputs.extend([s.input_min_record, s.input_max_record])
        if s.output_min_record is not None and s.output_max_record is not None:
            all_record_outputs.extend([s.output_min_record, s.output_max_record])

    result = {
        "server": server,
        "run_id": args.run_id,
        "session_count": len(sessions),
        "sample_size": len(sample_sessions),
        "seed": args.seed,
        "detail_ok_nonempty_count": len(with_details),
        "detail_empty_or_missing_count": len(sessions) - len(with_details),
        "sample_detail_ok_nonempty_count": len(sample_with_details),
        "turns_from_session_list": {
            "sample": basic([int(s.get("record_count") or 0) for s in sample_sessions]),
            "all": basic([int(s.get("record_count") or 0) for s in sessions]),
        },
        "trajectory_token_totals_from_details": {
            "sample": {
                "input": basic([s.input_sum for s in sample_with_details]),
                "output": basic([s.output_sum for s in sample_with_details]),
            },
            "all": {
                "input": basic([s.input_sum for s in with_details]),
                "output": basic([s.output_sum for s in with_details]),
            },
        },
        "single_record_token_extremes_from_details": {
            "input_min": min((s.input_min_record for s in with_details if s.input_min_record is not None), default=None),
            "input_max": max((s.input_max_record for s in with_details if s.input_max_record is not None), default=None),
            "output_min": min((s.output_min_record for s in with_details if s.output_min_record is not None), default=None),
            "output_max": max((s.output_max_record for s in with_details if s.output_max_record is not None), default=None),
        },
        "mismatch_counts": {
            "detail_turns_differs_from_list": sum(1 for s in summaries if s.ok and s.detail_turns != s.listed_turns),
            "detail_zero_but_list_nonzero": sum(1 for s in summaries if s.ok and s.detail_turns == 0 and s.listed_turns > 0),
            "request_errors": sum(1 for s in summaries if not s.ok),
        },
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
