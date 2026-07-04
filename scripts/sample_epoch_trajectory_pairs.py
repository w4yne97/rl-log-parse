#!/usr/bin/env python3
"""Randomly sample complete repeated-instance trajectory pairs for epoch analysis."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import random
import re
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_VIEWER_FIELDS = "prompt_tokens,completion_tokens,total_tokens,processing_duration_ms,start_time,end_time,error"
BEHAVIOR_VIEWER_FIELDS = DEFAULT_VIEWER_FIELDS + ",messages,raw_response,text_response,response_text,error_traceback"
NUMERIC_FIELDS = [
    "turns",
    "tool_calls",
    "patch_size",
    "model_query_time_sum",
    "model_query_time_avg",
    "env_execution_time_sum",
    "first_prompt_len",
    "full_trajectory_len",
    "num_rounds",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def to_int(value: Any) -> int | None:
    number = to_float(value)
    if number is None:
        return None
    return int(number)


def split_sessions(value: str) -> list[str]:
    return [part for part in (value or "").split("|") if part]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def basic(values: list[Any]) -> dict[str, Any]:
    vals = [float(v) for v in values if to_float(v) is not None]
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "mean": statistics.fmean(vals),
        "min": min(vals),
        "p50": percentile(vals, 0.50),
        "p90": percentile(vals, 0.90),
        "max": max(vals),
    }


def load_metrics(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_csv(path)
    by_session: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = row.get("session_id")
        if not sid:
            continue
        converted: dict[str, Any] = dict(row)
        for field in NUMERIC_FIELDS + ["step", "rollout_idx", "C", "reward"]:
            if field in converted:
                number = to_float(converted[field])
                converted[field] = number if number is not None else converted[field]
        by_session[sid] = converted
    return by_session


def load_viewer_csv(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    rows = read_csv(path)
    return {row["session_id"]: row for row in rows if row.get("session_id")}


def get_json(url: str, timeout: float) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_viewer_one(server: str, session_id: str, fields: str, limit: int, timeout: float, retries: int) -> dict[str, Any]:
    url = f"{server.rstrip('/')}/trajectories/{urllib.parse.quote(session_id, safe='')}?limit={limit}&fields={urllib.parse.quote(fields)}"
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
                "session_id": session_id,
                "viewer_ok": True,
                "viewer_error": None,
                "detail_turns": len(records),
                "prompt_tokens_sum": sum(prompt_tokens),
                "completion_tokens_sum": sum(completion_tokens),
                "total_tokens_sum": sum(total_tokens),
                "record_error_count": len(errors),
                "first_error": errors[0][:240] if errors else None,
                "first_start_time": min(starts) if starts else None,
                "last_start_time": max(starts) if starts else None,
                "records": normalize_viewer_records(records),
                "behavior_events": extract_behavior_events(records),
            }
        except Exception as exc:  # noqa: BLE001 - diagnostic script
            last_error = repr(exc)
            if attempt < retries:
                time.sleep(0.2 * (attempt + 1))
    return {
        "session_id": session_id,
        "viewer_ok": False,
        "viewer_error": last_error,
        "detail_turns": 0,
        "prompt_tokens_sum": 0,
        "completion_tokens_sum": 0,
        "total_tokens_sum": 0,
        "record_error_count": 0,
        "first_error": None,
        "first_start_time": None,
        "last_start_time": None,
        "records": [],
        "behavior_events": [],
    }


def fetch_viewer(server: str | None, session_ids: list[str], fields: str, limit: int, timeout: float, retries: int, workers: int) -> dict[str, dict[str, Any]]:
    if not server:
        return {}
    results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        future_map = {
            executor.submit(fetch_viewer_one, server, sid, fields, limit, timeout, retries): sid
            for sid in session_ids
        }
        for future in concurrent.futures.as_completed(future_map):
            row = future.result()
            results[row["session_id"]] = row
    return results



def compact_path(path: str) -> str:
    path = path.strip().strip("'\" ,:;()[]{}")
    path = re.sub(r"^(?:a/|b/|\./)", "", path)
    path = re.sub(r"^/testbed/", "", path)
    if path in {"", "/testbed", "testbed"}:
        return ""
    if path.startswith(("//", "http://", "https://", "/opt/")):
        return ""
    if "." not in Path(path).name:
        return ""
    return path


def extract_paths(text: str) -> list[str]:
    paths = re.findall(r"(?:/testbed/)?[A-Za-z0-9_./-]*(?:tests?/)?[A-Za-z0-9_.-]+\.(?:py|toml|yaml|yml|ini|cfg|rst|md|txt)", text or "")
    seen: list[str] = []
    for path in paths:
        cleaned = compact_path(path)
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen


def safe_json_loads(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    try:
        loaded = json.loads(value)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def command_kind(command: str) -> str:
    lower = command.lower()
    if re.search(r"\b(pytest|tox|unittest|run_tests|/run_tests\.sh|python\s+-m\s+pytest|python\s+-m\s+unittest)\b", lower):
        return "test"
    if re.search(r"\b(rg|grep|find|ls|cat|sed\s+-n|head|tail|git\s+grep)\b", lower):
        return "inspect"
    if "apply_patch" in lower or "sed -i" in lower or "str_replace" in lower or "cat >" in lower or "tee " in lower:
        return "edit"
    if "git diff" in lower or "git status" in lower:
        return "status"
    return "command"


def event_from_tool_call(turn_index: int, call: dict[str, Any]) -> dict[str, Any] | None:
    function = call.get("function") or {}
    name = function.get("name") or call.get("name")
    args = safe_json_loads(function.get("arguments") or call.get("arguments"))
    event_id = call.get("id") or f"turn-{turn_index}-{name}-{len(str(args))}"
    if name == "terminal":
        command = str(args.get("command") or "")
        kind = command_kind(command)
        return {
            "id": event_id,
            "turn_index": turn_index,
            "kind": kind,
            "tool": "terminal",
            "command": command,
            "files": extract_paths(command),
            "evidence": command[:500],
        }
    if name == "file_editor":
        path = compact_path(str(args.get("path") or args.get("file_path") or ""))
        files = [path] if path else extract_paths(json.dumps(args, ensure_ascii=False))
        return {
            "id": event_id,
            "turn_index": turn_index,
            "kind": "edit",
            "tool": "file_editor",
            "command": str(args.get("command") or ""),
            "files": files,
            "evidence": json.dumps({k: args.get(k) for k in ["command", "path", "file_path"] if k in args}, ensure_ascii=False)[:500],
        }
    return None


def extract_behavior_events(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events_by_id: dict[str, dict[str, Any]] = {}
    understanding_seen: set[str] = set()
    sequence_index = 0
    for _record_index, record in enumerate(records, start=1):
        messages = record.get("messages") or []
        if not isinstance(messages, list):
            continue
        for message in messages:
            sequence_index += 1
            turn_index = sequence_index
            role = message.get("role")
            content = str(message.get("content") or "")
            if role == "assistant" and content:
                lower = content.lower()
                if any(word in lower for word in ["issue", "problem", "bug", "root cause", "this looks", "fix", "failing"]):
                    key = content[:240]
                    if key not in understanding_seen:
                        understanding_seen.add(key)
                        events_by_id[f"understand-{len(understanding_seen)}"] = {
                            "id": f"understand-{len(understanding_seen)}",
                            "turn_index": turn_index,
                            "kind": "understand",
                            "tool": "assistant",
                            "command": "",
                            "files": extract_paths(content),
                            "evidence": content[:500],
                        }
            for call in message.get("tool_calls") or []:
                event = event_from_tool_call(turn_index, call)
                if event:
                    events_by_id[event["id"]] = event
            if role == "tool":
                tool_call_id = message.get("tool_call_id")
                if tool_call_id and tool_call_id in events_by_id:
                    event = events_by_id[tool_call_id]
                    event["result_evidence"] = content[:500]
                    event["result_files"] = extract_paths(content)
                    event["files"] = list(dict.fromkeys((event.get("files") or []) + event["result_files"]))
                    lower = content.lower()
                    event["success"] = "exit code 0" in lower or " passed" in lower or "all final tests passed" in lower
                    event["failed"] = "failed" in lower or "traceback" in lower or "exit code 1" in lower
    return sorted(events_by_id.values(), key=lambda event: (event.get("turn_index") or 0, event.get("id") or ""))


def is_test_file(path: str) -> bool:
    lower = path.lower()
    name = Path(lower).name
    return lower.startswith("tests/") or "/tests/" in lower or name.startswith("test_") or name.endswith("_test.py")


def summarize_behavior(events: list[dict[str, Any]]) -> dict[str, Any]:
    first_edit_idx = min([event["turn_index"] for event in events if event.get("kind") == "edit"], default=None)
    inspect_events = [event for event in events if event.get("kind") == "inspect"]
    test_events = [event for event in events if event.get("kind") == "test"]
    edit_events = [event for event in events if event.get("kind") == "edit"]
    understand_events = [event for event in events if event.get("kind") == "understand"]
    edited_files = list(dict.fromkeys(compact_path(path) for event in edit_events for path in event.get("files", []) if compact_path(path)))
    inspected_files = list(dict.fromkeys(compact_path(path) for event in inspect_events for path in event.get("files", []) if compact_path(path)))
    test_files = list(dict.fromkeys(path for path in edited_files if is_test_file(path)))
    test_files.extend(path for event in test_events for path in event.get("files", []) if is_test_file(path) and path not in test_files)
    reproduced = any(event.get("turn_index", 10**9) < first_edit_idx and event.get("failed") for event in test_events) if first_edit_idx is not None else False
    ran_after = any(event.get("turn_index", -1) > first_edit_idx for event in test_events) if first_edit_idx is not None else False
    passed_after = any(event.get("turn_index", -1) > first_edit_idx and event.get("success") for event in test_events) if first_edit_idx is not None else False
    edited_basenames = {Path(path).name for path in edited_files}
    inspected_basenames = {Path(path).name for path in inspected_files}
    located_problem_file = bool(inspect_events) and (not edited_basenames or bool(edited_basenames & inspected_basenames) or bool(inspected_files))
    return {
        "event_count": len(events),
        "located_problem_file": located_problem_file,
        "understood_issue": bool(understand_events),
        "reproduced_before_edit": reproduced,
        "edited_code": bool(edit_events),
        "wrote_or_modified_tests": bool(test_files),
        "ran_tests_after_edit": ran_after,
        "tests_passed_after_edit": passed_after,
        "inspected_files": inspected_files[:12],
        "edited_files": edited_files[:12],
        "test_files_touched": test_files[:12],
        "key_events": [
            {k: event.get(k) for k in ["turn_index", "kind", "tool", "command", "files", "success", "failed", "evidence", "result_evidence"]}
            for event in events
            if event.get("kind") in {"inspect", "test", "edit", "understand"}
        ][:20],
    }


def normalize_viewer_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    cumulative_tokens = 0
    cumulative_duration = 0.0
    for idx, rec in enumerate(records, start=1):
        prompt = to_int(rec.get("prompt_tokens")) or 0
        completion = to_int(rec.get("completion_tokens")) or 0
        total = to_int(rec.get("total_tokens")) or prompt + completion
        duration = to_float(rec.get("processing_duration_ms") or rec.get("duration_ms") or rec.get("latency_ms")) or 0.0
        cumulative_tokens += total
        cumulative_duration += duration
        error = rec.get("error")
        normalized.append(
            {
                "turn_index": idx,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total,
                "processing_duration_ms": duration,
                "cumulative_total_tokens": cumulative_tokens,
                "cumulative_duration_ms": cumulative_duration,
                "start_time": rec.get("start_time"),
                "end_time": rec.get("end_time"),
                "error": str(error)[:240] if error else None,
            }
        )
    return normalized


def trajectory_score(row: dict[str, Any]) -> tuple[int, float, float, float, str]:
    complete_fields = sum(1 for field in ["turns", "tool_calls", "patch_size", "model_query_time_sum", "full_trajectory_len"] if to_float(row.get(field)) is not None)
    return (
        complete_fields,
        to_float(row.get("full_trajectory_len")) or 0.0,
        to_float(row.get("turns")) or 0.0,
        to_float(row.get("tool_calls")) or 0.0,
        str(row.get("session_id")),
    )


def choose_session(sessions: list[str], metrics_by_session: dict[str, dict[str, Any]], reward: int) -> str | None:
    rows = [metrics_by_session[sid] for sid in sessions if sid in metrics_by_session and int(to_int(metrics_by_session[sid].get("reward")) or 0) == reward]
    if not rows:
        return None
    return sorted(rows, key=trajectory_score, reverse=True)[0].get("session_id")


def phase_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not records:
        return []
    labels = ["early", "middle", "late"]
    chunks: list[dict[str, Any]] = []
    n = len(records)
    for idx, label in enumerate(labels):
        start = idx * n // 3
        end = (idx + 1) * n // 3
        subset = records[start:end] or records[max(0, min(start, n - 1)): min(n, max(start + 1, end))]
        chunks.append(
            {
                "phase": label,
                "turn_start": subset[0]["turn_index"],
                "turn_end": subset[-1]["turn_index"],
                "turns": len(subset),
                "total_tokens": sum(int(row.get("total_tokens") or 0) for row in subset),
                "duration_ms": sum(float(row.get("processing_duration_ms") or 0) for row in subset),
                "error_count": sum(1 for row in subset if row.get("error")),
            }
        )
    return chunks


def summarize_step_level(session_id: str | None, metrics_by_session: dict[str, dict[str, Any]], viewer_by_session: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not session_id:
        return {"session_id": None, "missing": True, "step_count": 0, "steps": []}
    metric = metrics_by_session.get(session_id, {})
    viewer = viewer_by_session.get(session_id, {})
    steps = viewer.get("records") or []
    behavior_events = viewer.get("behavior_events") or []
    return {
        "session_id": session_id,
        "rollout_idx": to_int(metric.get("rollout_idx")),
        "reward": to_int(metric.get("reward")),
        "turns": to_int(metric.get("turns")),
        "tool_calls": to_int(metric.get("tool_calls")),
        "patch_size": to_int(metric.get("patch_size")),
        "model_query_time_sum": to_float(metric.get("model_query_time_sum")),
        "full_trajectory_len": to_int(metric.get("full_trajectory_len")),
        "num_rounds": to_int(metric.get("num_rounds")),
        "submitted": metric.get("submitted"),
        "exit_reason": metric.get("exit_reason"),
        "viewer_ok": viewer.get("viewer_ok"),
        "viewer_error": viewer.get("viewer_error"),
        "step_count": len(steps),
        "total_tokens_sum": sum(int(row.get("total_tokens") or 0) for row in steps),
        "duration_ms_sum": sum(float(row.get("processing_duration_ms") or 0) for row in steps),
        "record_error_count": sum(1 for row in steps if row.get("error")),
        "phase_summary": phase_summary(steps),
        "steps": steps,
        "behavior": summarize_behavior(behavior_events),
    }


def step_level_notes(transition: str, first: dict[str, Any], later: dict[str, Any]) -> list[str]:
    direction = "前轮失败、后轮通过" if transition == "fail_to_pass" else "前轮通过、后轮失败"
    notes = [
        f"逐步对比：{direction}；turn/record 数 {first.get('step_count')} -> {later.get('step_count')}，总 token {first.get('total_tokens_sum')} -> {later.get('total_tokens_sum')}。"
    ]
    duration_delta = (later.get("duration_ms_sum") or 0) - (first.get("duration_ms_sum") or 0)
    token_delta = (later.get("total_tokens_sum") or 0) - (first.get("total_tokens_sum") or 0)
    notes.append(f"累计 token 变化 {token_delta:+.0f}，viewer record 耗时变化 {duration_delta:+.0f} ms。")
    notes.append(
        f"结构化轨迹指标：turns {first.get('turns')} -> {later.get('turns')}，tool_calls {first.get('tool_calls')} -> {later.get('tool_calls')}，patch_size {first.get('patch_size')} -> {later.get('patch_size')}。"
    )
    if first.get("record_error_count") or later.get("record_error_count"):
        notes.append(f"viewer record error_count {first.get('record_error_count')} -> {later.get('record_error_count')}。")
    return notes


def build_step_level_comparisons(
    samples: list[dict[str, Any]],
    metrics_by_session: dict[str, dict[str, Any]],
    viewer_by_session: dict[str, dict[str, Any]],
    sample_numbers: list[int] | None = None,
) -> list[dict[str, Any]]:
    selected_numbers = set(sample_numbers or [])
    comparisons: list[dict[str, Any]] = []
    for sample_number, sample in enumerate(samples, start=1):
        if selected_numbers and sample_number not in selected_numbers:
            continue
        transitions = [
            ("fail_to_pass", choose_session(sample["first_sessions"], metrics_by_session, 0), choose_session(sample["later_sessions"], metrics_by_session, 1)),
            ("pass_to_fail", choose_session(sample["first_sessions"], metrics_by_session, 1), choose_session(sample["later_sessions"], metrics_by_session, 0)),
        ]
        for transition, first_sid, later_sid in transitions:
            if not first_sid or not later_sid:
                continue
            first = summarize_step_level(first_sid, metrics_by_session, viewer_by_session)
            later = summarize_step_level(later_sid, metrics_by_session, viewer_by_session)
            comparisons.append(
                {
                    "sample_number": sample_number,
                    "dataset_instance": sample.get("dataset_instance"),
                    "transition": transition,
                    "first_step": sample.get("first_step"),
                    "later_step": sample.get("later_step"),
                    "first": first,
                    "later": later,
                    "notes": step_level_notes(transition, first, later),
                }
            )
    return comparisons


def complete_candidates(comparison_rows: list[dict[str, str]], metrics_by_session: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row in comparison_rows:
        first_sessions = split_sessions(row.get("first_sessions", ""))
        later_sessions = split_sessions(row.get("later_sessions", ""))
        if len(first_sessions) != 8 or len(later_sessions) != 8:
            continue
        missing = [sid for sid in first_sessions + later_sessions if sid not in metrics_by_session]
        if missing:
            continue
        candidates.append(
            {
                "dataset_instance": row.get("dataset_instance", ""),
                "first_step": to_int(row.get("first_step")),
                "later_step": to_int(row.get("later_step")),
                "C_first": to_int(row.get("C_first")),
                "C_later": to_int(row.get("C_later")),
                "delta_C": to_int(row.get("delta_C")),
                "seq_first": row.get("seq_first", ""),
                "seq_later": row.get("seq_later", ""),
                "first_sessions": first_sessions,
                "later_sessions": later_sessions,
            }
        )
    candidates.sort(key=lambda item: (item["dataset_instance"], item["first_step"] or -1, item["later_step"] or -1))
    return candidates


def summarize_side(sessions: list[str], metrics_by_session: dict[str, dict[str, Any]], viewer_by_session: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [metrics_by_session[sid] for sid in sessions]
    viewer_rows = [viewer_by_session[sid] for sid in sessions if sid in viewer_by_session]
    rewards = [int(to_int(row.get("reward")) or 0) for row in rows]
    summary: dict[str, Any] = {
        "rollout_count": len(rows),
        "reward_seq": "".join(str(value) for value in rewards),
        "reward_1": sum(rewards),
        "submitted_count": sum(1 for row in rows if str(row.get("submitted")).lower() == "true"),
        "exit_reason_counts": dict(collections.Counter(str(row.get("exit_reason") or "") for row in rows)),
        "representative_sessions": representative_sessions(rows),
    }
    for field in NUMERIC_FIELDS:
        summary[field] = basic([row.get(field) for row in rows])
    if viewer_rows:
        summary["viewer"] = {
            "fetched": len(viewer_rows),
            "ok": sum(1 for row in viewer_rows if str(row.get("viewer_ok")).lower() == "true" or row.get("viewer_ok") is True),
            "detail_turns": basic([row.get("detail_turns") for row in viewer_rows]),
            "prompt_tokens_sum": basic([row.get("prompt_tokens_sum") for row in viewer_rows]),
            "completion_tokens_sum": basic([row.get("completion_tokens_sum") for row in viewer_rows]),
            "total_tokens_sum": basic([row.get("total_tokens_sum") for row in viewer_rows]),
            "record_error_count": sum(int(to_int(row.get("record_error_count")) or 0) for row in viewer_rows),
        }
    else:
        summary["viewer"] = {"fetched": 0}
    return summary


def representative_sessions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reps: list[dict[str, Any]] = []
    for reward in (1, 0):
        subset = [row for row in rows if int(to_int(row.get("reward")) or 0) == reward]
        if not subset:
            continue
        chosen = sorted(subset, key=lambda row: (to_float(row.get("full_trajectory_len")) or -1, str(row.get("session_id"))), reverse=True)[0]
        reps.append(
            {
                "label": "longest_success" if reward == 1 else "longest_failure",
                "session_id": chosen.get("session_id"),
                "rollout_idx": to_int(chosen.get("rollout_idx")),
                "reward": reward,
                "turns": to_int(chosen.get("turns")),
                "tool_calls": to_int(chosen.get("tool_calls")),
                "full_trajectory_len": to_int(chosen.get("full_trajectory_len")),
                "patch_size": to_int(chosen.get("patch_size")),
            }
        )
    return reps


def mean_of(summary: dict[str, Any], field: str) -> float | None:
    value = summary.get(field, {})
    if isinstance(value, dict):
        return value.get("mean")
    return None


def fmt_delta(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:+.1f}"


def pattern_notes(pair: dict[str, Any], first: dict[str, Any], later: dict[str, Any]) -> list[str]:
    notes = [
        f"pass@8 从 {pair['C_first']} 变为 {pair['C_later']}，delta_C={pair['delta_C']}; reward 序列 {pair['seq_first']} -> {pair['seq_later']}。"
    ]
    metric_labels = [
        ("turns", "平均 turns"),
        ("tool_calls", "平均 tool_calls"),
        ("model_query_time_sum", "平均模型查询耗时"),
        ("full_trajectory_len", "平均完整轨迹长度"),
        ("num_rounds", "平均 round 数"),
        ("patch_size", "平均 patch_size"),
    ]
    shifts = []
    for field, label in metric_labels:
        a = mean_of(first, field)
        b = mean_of(later, field)
        if a is None or b is None:
            continue
        shifts.append((abs(b - a), f"{label} {a:.1f} -> {b:.1f} ({fmt_delta(b - a)})"))
    shifts.sort(reverse=True)
    notes.extend(text for _size, text in shifts[:4])
    first_viewer = first.get("viewer", {})
    later_viewer = later.get("viewer", {})
    if first_viewer.get("fetched") or later_viewer.get("fetched"):
        notes.append(
            f"viewer 拉取 {first_viewer.get('fetched', 0)}/8 -> {later_viewer.get('fetched', 0)}/8，record_error_count {first_viewer.get('record_error_count', 0)} -> {later_viewer.get('record_error_count', 0)}。"
        )
    return notes


def build_samples(
    comparison_rows: list[dict[str, str]],
    metrics_by_session: dict[str, dict[str, Any]],
    viewer_by_session: dict[str, dict[str, Any]],
    sample_size: int,
    seed: int,
) -> dict[str, Any]:
    candidates = complete_candidates(comparison_rows, metrics_by_session)
    rng = random.Random(seed)
    selected = rng.sample(candidates, min(sample_size, len(candidates)))
    samples = []
    for pair in selected:
        first = summarize_side(pair["first_sessions"], metrics_by_session, viewer_by_session)
        later = summarize_side(pair["later_sessions"], metrics_by_session, viewer_by_session)
        samples.append(
            {
                "dataset_instance": pair["dataset_instance"],
                "first_step": pair["first_step"],
                "later_step": pair["later_step"],
                "C_first": pair["C_first"],
                "C_later": pair["C_later"],
                "delta_C": pair["delta_C"],
                "seq_first": pair["seq_first"],
                "seq_later": pair["seq_later"],
                "first_sessions": pair["first_sessions"],
                "later_sessions": pair["later_sessions"],
                "first": first,
                "later": later,
                "pattern_notes": pattern_notes(pair, first, later),
            }
        )
    return {
        "seed": seed,
        "requested_sample_size": sample_size,
        "complete_candidate_count": len(candidates),
        "sample_count": len(samples),
        "warning": None if len(samples) >= sample_size else f"Only {len(samples)} complete candidates were available.",
        "samples": samples,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def metric_line(summary: dict[str, Any], field: str) -> str:
    stats = summary.get(field, {})
    if not isinstance(stats, dict) or not stats.get("count"):
        return "NA"
    return f"mean={stats.get('mean'):.1f}, p90={stats.get('p90'):.1f}, max={stats.get('max'):.1f}"


def yes_no(value: Any) -> str:
    return "是" if value else "否"


def behavior_markdown_lines(label: str, behavior: dict[str, Any]) -> list[str]:
    if not behavior:
        return [f"- {label} 行为摘要: 无 viewer content 证据"]
    return [
        f"- {label} 行为摘要: 定位文件={yes_no(behavior.get('located_problem_file'))}, 理解问题={yes_no(behavior.get('understood_issue'))}, 先复现={yes_no(behavior.get('reproduced_before_edit'))}, 编辑代码={yes_no(behavior.get('edited_code'))}, 写/改测试={yes_no(behavior.get('wrote_or_modified_tests'))}, 后测={yes_no(behavior.get('ran_tests_after_edit'))}, 后测通过={yes_no(behavior.get('tests_passed_after_edit'))}",
        f"- {label} inspected_files: {', '.join(behavior.get('inspected_files') or []) or '无'}",
        f"- {label} edited_files: {', '.join(behavior.get('edited_files') or []) or '无'}",
        f"- {label} test_files: {', '.join(behavior.get('test_files_touched') or []) or '无'}",
    ]


def append_step_level_markdown(lines: list[str], comparisons: list[dict[str, Any]]) -> None:
    if not comparisons:
        return
    lines.extend(["", "# 样本4/5 step-level 轨迹对照", ""])
    for item in comparisons:
        label = "前失败后通过" if item["transition"] == "fail_to_pass" else "前通过后失败"
        first = item["first"]
        later = item["later"]
        lines.extend(
            [
                f"## 样本 {item['sample_number']} `{item['dataset_instance']}`：{label}",
                "",
                f"- session: `{first['session_id']}` -> `{later['session_id']}`",
                f"- reward: {first.get('reward')} -> {later.get('reward')}; rollout_idx: {first.get('rollout_idx')} -> {later.get('rollout_idx')}",
                f"- viewer records: {first.get('step_count')} -> {later.get('step_count')}; total_tokens: {first.get('total_tokens_sum')} -> {later.get('total_tokens_sum')}",
                f"- turns/tool_calls/patch_size: {first.get('turns')}/{first.get('tool_calls')}/{first.get('patch_size')} -> {later.get('turns')}/{later.get('tool_calls')}/{later.get('patch_size')}",
                "",
                "观察:",
            ]
        )
        lines.extend(f"- {note}" for note in item["notes"])
        lines.extend(behavior_markdown_lines("first", first.get("behavior") or {}))
        lines.extend(behavior_markdown_lines("later", later.get("behavior") or {}))
        lines.extend(["", "阶段拆解:", "", "| side | phase | turns | token | duration_ms | errors |", "| --- | --- | ---: | ---: | ---: | ---: |"])
        for side_name, side in (("first", first), ("later", later)):
            for phase in side.get("phase_summary", []):
                lines.append(
                    f"| {side_name} | {phase['phase']} {phase['turn_start']}-{phase['turn_end']} | {phase['turns']} | {phase['total_tokens']} | {phase['duration_ms']:.0f} | {phase['error_count']} |"
                )
        lines.append("")


def write_step_level_markdown(path: Path, comparisons: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    append_step_level_markdown(lines, comparisons)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# 随机完整轨迹对比样本",
        "",
        f"- 随机种子: `{payload['seed']}`",
        f"- 完整候选对: `{payload['complete_candidate_count']}`",
        f"- 输出样本数: `{payload['sample_count']}`",
    ]
    if payload.get("warning"):
        lines.append(f"- 警告: {payload['warning']}")
    lines.append("")
    for idx, sample in enumerate(payload["samples"], start=1):
        lines.extend(
            [
                f"## 样本 {idx}: `{sample['dataset_instance']}`",
                "",
                f"- step: {sample['first_step']} -> {sample['later_step']}",
                f"- pass@8: {sample['C_first']} -> {sample['C_later']} (delta {sample['delta_C']})",
                f"- reward 序列: `{sample['seq_first']}` -> `{sample['seq_later']}`",
                f"- turns: {metric_line(sample['first'], 'turns')} -> {metric_line(sample['later'], 'turns')}",
                f"- tool_calls: {metric_line(sample['first'], 'tool_calls')} -> {metric_line(sample['later'], 'tool_calls')}",
                f"- full_trajectory_len: {metric_line(sample['first'], 'full_trajectory_len')} -> {metric_line(sample['later'], 'full_trajectory_len')}",
                f"- model_query_time_sum: {metric_line(sample['first'], 'model_query_time_sum')} -> {metric_line(sample['later'], 'model_query_time_sum')}",
                f"- 代表轨迹(first): {', '.join(rep['session_id'] for rep in sample['first']['representative_sessions'])}",
                f"- 代表轨迹(later): {', '.join(rep['session_id'] for rep in sample['later']['representative_sessions'])}",
                "",
                "详细观察:",
            ]
        )
        lines.extend(f"- {note}" for note in sample["pattern_notes"])
        lines.append("")
    append_step_level_markdown(lines, payload.get("step_level_comparisons", []))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    comparison_csv: Path,
    metrics_csv: Path,
    viewer_csv: Path | None,
    server: str | None,
    sample_size: int,
    seed: int,
    output_json: Path,
    output_md: Path,
    fields: str,
    limit: int,
    timeout: float,
    retries: int,
    workers: int,
    step_sample_numbers: list[int] | None = None,
    output_step_json: Path | None = None,
    output_step_md: Path | None = None,
) -> dict[str, Any]:
    comparison_rows = read_csv(comparison_csv)
    metrics_by_session = load_metrics(metrics_csv)
    viewer_by_session = load_viewer_csv(viewer_csv)
    initial = build_samples(comparison_rows, metrics_by_session, viewer_by_session, sample_size, seed)
    if server and initial["samples"]:
        session_ids = sorted(
            {
                sid
                for sample in initial["samples"]
                for sid in sample["first_sessions"] + sample["later_sessions"]
            }
        )
        viewer_by_session.update(fetch_viewer(server, session_ids, fields, limit, timeout, retries, workers))
        initial = build_samples(comparison_rows, metrics_by_session, viewer_by_session, sample_size, seed)
    step_level_comparisons = build_step_level_comparisons(initial["samples"], metrics_by_session, viewer_by_session, step_sample_numbers or [4, 5])
    if server and step_level_comparisons:
        behavior_session_ids = sorted({side["session_id"] for item in step_level_comparisons for side in [item["first"], item["later"]] if side.get("session_id")})
        viewer_by_session.update(fetch_viewer(server, behavior_session_ids, BEHAVIOR_VIEWER_FIELDS, limit, timeout, retries, workers))
        initial = build_samples(comparison_rows, metrics_by_session, viewer_by_session, sample_size, seed)
        step_level_comparisons = build_step_level_comparisons(initial["samples"], metrics_by_session, viewer_by_session, step_sample_numbers or [4, 5])
    initial["step_level_comparisons"] = step_level_comparisons
    if output_step_json:
        write_json(output_step_json, {"step_level_comparisons": step_level_comparisons})
    if output_step_md:
        write_step_level_markdown(output_step_md, step_level_comparisons)
    initial["comparison_csv"] = str(comparison_csv)
    initial["metrics_csv"] = str(metrics_csv)
    initial["viewer_csv"] = str(viewer_csv) if viewer_csv else None
    initial["server"] = server.rstrip("/") if server else None
    write_json(output_json, initial)
    write_markdown(output_md, initial)
    return initial


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-csv", required=True, type=Path)
    parser.add_argument("--metrics-csv", required=True, type=Path)
    parser.add_argument("--viewer-csv", type=Path)
    parser.add_argument("--server")
    parser.add_argument("--sample-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--output-step-json", type=Path)
    parser.add_argument("--output-step-md", type=Path)
    parser.add_argument("--step-sample-numbers", default="4,5")
    parser.add_argument("--fields", default=DEFAULT_VIEWER_FIELDS)
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run(
        comparison_csv=args.comparison_csv,
        metrics_csv=args.metrics_csv,
        viewer_csv=args.viewer_csv,
        server=args.server,
        sample_size=args.sample_size,
        seed=args.seed,
        output_json=args.output_json,
        output_md=args.output_md,
        fields=args.fields,
        limit=args.limit,
        timeout=args.timeout,
        retries=args.retries,
        workers=args.workers,
        step_sample_numbers=[int(part) for part in args.step_sample_numbers.split(",") if part.strip()],
        output_step_json=args.output_step_json,
        output_step_md=args.output_step_md,
    )
    print(json.dumps({k: result[k] for k in ["seed", "complete_candidate_count", "sample_count", "warning"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
