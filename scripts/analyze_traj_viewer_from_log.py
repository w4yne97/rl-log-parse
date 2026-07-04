#!/usr/bin/env python3
"""Join Timely RL log rewards with trajectory viewer detail records.

This avoids the heavy /trajectories?run_id=... listing endpoint by taking req_id
(session_id) values directly from the worker log and then fetching selected session
details from the viewer API.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import csv
import json
import statistics
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import analyze_rl_log as base


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def basic(values: list[int | float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "mean": statistics.fmean(vals),
        "min": min(vals),
        "p50": percentile(vals, 0.50),
        "p90": percentile(vals, 0.90),
        "p95": percentile(vals, 0.95),
        "max": max(vals),
    }


def parse_log_rows(log_path: Path) -> list[dict[str, Any]]:
    traj_to_instance: dict[str, str] = {}
    map_lines: dict[str, int] = {}
    rewards: list[tuple[int, str, float]] = []
    metrics: list[dict[str, Any]] = []

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = base.clean(raw_line)

            refined = base.TIMELY_REFINED_SAMPLE_RE.search(line)
            if refined:
                traj_to_instance[refined.group(1)] = refined.group(2)
                map_lines[refined.group(1)] = line_no

            if "trajectory_id='" in line:
                tm = base.TIMELY_TRAJ_RE.search(line)
                if tm:
                    instance_id = None
                    for pattern in base.TIMELY_INSTANCE_PATTERNS:
                        im = pattern.search(line)
                        if im:
                            instance_id = im.group(1)
                            break
                    if instance_id:
                        traj_to_instance[tm.group(1)] = instance_id
                        map_lines[tm.group(1)] = line_no

            if "Reward 统计" in line:
                for tid, reward in base._reward_updates_from_line(line).items():
                    rewards.append((line_no, tid, reward))

            if "timely/reward/mean" in line:
                mm = base.TIMELY_METRIC_RE.search(line)
                if mm:
                    metrics.append({"line": line_no, "step": int(mm.group(1)), "mean": float(mm.group(2))})

    if not rewards or not metrics:
        return []

    metric_lines = [metric["line"] for metric in metrics]
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for line_no, tid, reward in rewards:
        metric_idx = bisect.bisect_left(metric_lines, line_no)
        step = metrics[metric_idx]["step"] if metric_idx < len(metrics) else metrics[-1]["step"] + 1
        instance_id = traj_to_instance.get(tid, f"UNKNOWN::{tid}")
        row = {
            "step": step,
            "session_id": tid,
            "sample_id": instance_id,
            "reward": int(reward == 1.0),
            "reward_line": line_no,
            "map_line": map_lines.get(tid),
        }
        rows.append(row)
        grouped[(step, instance_id)].append(row)

    for (_step, _instance), items in grouped.items():
        c_value = sum(item["reward"] for item in items)
        for rollout_idx, item in enumerate(sorted(items, key=lambda r: (r["reward_line"], r["session_id"])), start=1):
            item["rollout_idx"] = rollout_idx
            item["instance_rollout_count"] = len(items)
            item["C"] = c_value
    return rows


def choose_rows(rows: list[dict[str, Any]], step: int | None, max_sessions: int | None, include_partial: bool) -> list[dict[str, Any]]:
    selected = [row for row in rows if step is None or row["step"] == step]
    if not include_partial:
        counts = collections.Counter(row["step"] for row in rows)
        complete_steps = {s for s, count in counts.items() if count >= 256}
        selected = [row for row in selected if row["step"] in complete_steps]
    selected.sort(key=lambda r: (r["step"], r["sample_id"], r.get("rollout_idx") or 0, r["session_id"]))
    if max_sessions is not None:
        selected = selected[:max_sessions]
    return selected


def get_json(url: str, timeout: float) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_one(server: str, row: dict[str, Any], fields: str, limit: int, timeout: float, retries: int) -> dict[str, Any]:
    sid = row["session_id"]
    url = f"{server.rstrip('/')}/trajectories/{urllib.parse.quote(sid, safe='')}?limit={limit}&fields={urllib.parse.quote(fields)}"
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            data = get_json(url, timeout)
            records = data.get("records") or []
            prompt_tokens = [int(rec["prompt_tokens"]) for rec in records if rec.get("prompt_tokens") is not None]
            completion_tokens = [int(rec["completion_tokens"]) for rec in records if rec.get("completion_tokens") is not None]
            total_tokens = [int(rec["total_tokens"]) for rec in records if rec.get("total_tokens") is not None]
            errors = [str(rec.get("error")) for rec in records if rec.get("error")]
            starts = [str(rec.get("start_time")) for rec in records if rec.get("start_time")]
            return {
                **row,
                "viewer_ok": True,
                "viewer_error": None,
                "detail_turns": len(records),
                "prompt_tokens_sum": sum(prompt_tokens),
                "prompt_tokens_max": max(prompt_tokens) if prompt_tokens else None,
                "completion_tokens_sum": sum(completion_tokens),
                "completion_tokens_max": max(completion_tokens) if completion_tokens else None,
                "total_tokens_sum": sum(total_tokens),
                "total_tokens_max": max(total_tokens) if total_tokens else None,
                "record_error_count": len(errors),
                "first_error": errors[0][:240] if errors else None,
                "first_start_time": min(starts) if starts else None,
                "last_start_time": max(starts) if starts else None,
            }
        except Exception as exc:  # noqa: BLE001 - diagnostic script
            last_error = repr(exc)
            if attempt < retries:
                time.sleep(0.2 * (attempt + 1))
    return {
        **row,
        "viewer_ok": False,
        "viewer_error": last_error,
        "detail_turns": 0,
        "prompt_tokens_sum": 0,
        "prompt_tokens_max": None,
        "completion_tokens_sum": 0,
        "completion_tokens_max": None,
        "total_tokens_sum": 0,
        "total_tokens_max": None,
        "record_error_count": 0,
        "first_error": None,
        "first_start_time": None,
        "last_start_time": None,
    }


def summarize(rows: list[dict[str, Any]], fetched: list[dict[str, Any]], server: str, run_id: str) -> dict[str, Any]:
    ok = [row for row in fetched if row["viewer_ok"]]
    by_reward: dict[str, dict[str, Any]] = {}
    for reward in (0, 1):
        subset = [row for row in ok if row["reward"] == reward]
        by_reward[str(reward)] = {
            "rows": len(subset),
            "detail_turns": basic([row["detail_turns"] for row in subset]),
            "prompt_tokens_sum": basic([row["prompt_tokens_sum"] for row in subset]),
            "completion_tokens_sum": basic([row["completion_tokens_sum"] for row in subset]),
            "total_tokens_sum": basic([row["total_tokens_sum"] for row in subset]),
            "record_error_count": sum(int(row["record_error_count"] or 0) for row in subset),
        }

    by_c: dict[str, dict[str, Any]] = {}
    for c_value in sorted({int(row["C"]) for row in ok}):
        subset = [row for row in ok if int(row["C"]) == c_value]
        by_c[str(c_value)] = {
            "rows": len(subset),
            "samples": len({row["sample_id"] for row in subset}),
            "detail_turns": basic([row["detail_turns"] for row in subset]),
            "total_tokens_sum": basic([row["total_tokens_sum"] for row in subset]),
        }

    heavy = sorted(ok, key=lambda r: (r["total_tokens_sum"], r["detail_turns"]), reverse=True)[:20]
    error_rows = [row for row in ok if int(row["record_error_count"] or 0) > 0]
    return {
        "server": server.rstrip("/"),
        "run_id": run_id,
        "log_rows_total": len(rows),
        "fetched_rows": len(fetched),
        "viewer_ok_rows": len(ok),
        "viewer_error_rows": len(fetched) - len(ok),
        "steps": sorted({row["step"] for row in fetched}),
        "reward_counts": dict(collections.Counter(str(row["reward"]) for row in fetched)),
        "viewer_record_error_rows": len(error_rows),
        "viewer_record_error_count": sum(int(row["record_error_count"] or 0) for row in ok),
        "detail_turns": basic([row["detail_turns"] for row in ok]),
        "prompt_tokens_sum": basic([row["prompt_tokens_sum"] for row in ok]),
        "completion_tokens_sum": basic([row["completion_tokens_sum"] for row in ok]),
        "total_tokens_sum": basic([row["total_tokens_sum"] for row in ok]),
        "by_reward": by_reward,
        "by_C": by_c,
        "heavy_trajectory_examples": [
            {
                key: row.get(key)
                for key in [
                    "step", "sample_id", "session_id", "rollout_idx", "reward", "C",
                    "detail_turns", "prompt_tokens_sum", "completion_tokens_sum", "total_tokens_sum",
                    "record_error_count", "first_start_time", "last_start_time",
                ]
            }
            for row in heavy
        ],
        "record_error_examples": [
            {
                key: row.get(key)
                for key in ["step", "sample_id", "session_id", "reward", "C", "record_error_count", "first_error"]
            }
            for row in error_rows[:20]
        ],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "step", "sample_id", "session_id", "rollout_idx", "instance_rollout_count", "C", "reward",
        "viewer_ok", "viewer_error", "detail_turns", "prompt_tokens_sum", "prompt_tokens_max",
        "completion_tokens_sum", "completion_tokens_max", "total_tokens_sum", "total_tokens_max",
        "record_error_count", "first_error", "first_start_time", "last_start_time", "reward_line", "map_line",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--server", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--include-partial", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--fields", default="prompt_tokens,completion_tokens,total_tokens,start_time,error")
    parser.add_argument("--csv-output", required=True, type=Path)
    parser.add_argument("--json-output", required=True, type=Path)
    args = parser.parse_args()

    rows = parse_log_rows(args.log)
    selected = choose_rows(rows, args.step, args.max_sessions, args.include_partial)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        fetched = list(pool.map(lambda row: fetch_one(args.server, row, args.fields, args.limit, args.timeout, args.retries), selected))

    write_csv(args.csv_output, fetched)
    summary = summarize(rows, fetched, args.server, args.run_id)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
