#!/usr/bin/env python3
"""Analyze Pangu-Coder / agentic RL step logs.

The parser is intentionally conservative: final reward and final exit_reason are
joined by trajectory id, then canonical eval records are deduped by instance_id.
"""

from __future__ import annotations

import argparse
import csv
import collections
import html
import json
import re
from pathlib import Path
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_START_RE = re.compile(r"iteration:\s*(\d+),\s*generate_sequences:\s*len\(prompts\)=(\d+)")
OUTPUT_RE = re.compile(r"generate_sequences:\s*len\(output\)=(\d+)")
METRIC_RE = re.compile(r"step:(\d+)\s*-\s*([^:]+):(\S+)")
TASK_RE = re.compile(
    r"TaskResult\(instance_id='([^']+)',\s*turns=(\d+),\s*submitted=(True|False),\s*exit_reason=(.*?)\)\)\]"
)
TRAJ_RE = re.compile(r"traj_id': '([^']+)'")
TASK_STATUS_RE = re.compile(r"status='([^']+)',\s*result=TaskResult")
REWARD_TID_RE = re.compile(r"\(([^,()]+),(\d+)/(\d+)\)")
REWARD_SEGMENT_RE = re.compile(r"R=([01]\.0)\([^)]*\)=\d+\[(.*?)\](?=,\s*R=|$)")
REWARD_ITEM_RE = re.compile(r"'?\(([^,')]+)(?:,(\d+)/(\d+))?\)'?")
RETRY_RE = re.compile(r"\[retry\s+(\d+)/(\d+)\]\s+LLM API error\s+(\d+)")
TRAJ_SUCCESS_RE = re.compile(r"Get trajectory success,\s*session_id:\s*([^,]+),\s*count:\s*(\d+)")
TRAJ_RETRY_RE = re.compile(r"Retry\s+(\d+)/(\d+)\s+for session_id:\s*([^ ]+)\s+due to error:\s*(.*)")
GET_FILES_STATUS_JSON_RE = re.compile(r"trajectory_id:([^,]+).*action:ActionTypeE\.GET_FILES")
TIMELY_METRIC_RE = re.compile(r"step:(\d+)\s+-\s+.*?timely/reward/mean:([0-9.]+)")
TIMELY_PROCESS_RE = re.compile(r"process_message: coder_black_box_wrapper batch_id (\d+) iter (\d+) stamp \[([^\]]*)\]")
TIMELY_TRAJ_RE = re.compile(r"trajectory_id='([^']+)'")
TIMELY_INSTANCE_PATTERNS = (
    re.compile(r"'instance_id': '([^']+)'") ,
    re.compile(r"instance_id='([^']+)'") ,
    re.compile(r"'instance': '([^']+)'") ,
    re.compile(r"sample_id='([^']+)'") ,
)
TIMELY_REFINED_SAMPLE_RE = re.compile(
    r"Refining training data of 'coder_black_box_wrapper' req_id='([^']+)' sample_id='([^']+)' done\."
)
LINE_TID_PATTERNS = (
    re.compile(r"trajectory_id[:=]'?([^, '}\]]+)"),
    re.compile(r"trajectory_id': '([^']+)'"),
    re.compile(r"trajectory\s+([0-9]+-[^ ]+)\s+message"),
    re.compile(r"\[([0-9]+-[^\]]+)\]"),
)

RAY_REPEAT_RE = re.compile(r"\[repeated (\d+)x across cluster\]")
RAY_PREFIX_RE = re.compile(r"^\([^)]*\)\s*")
GLOBAL_STEP_RE = re.compile(r"training/global_step:(\d+)\b")
API_ERROR_CODE_RE = re.compile(r"LLM API error (\d+)", re.IGNORECASE)
ERROR_REWARD_MEAN_RE = re.compile(
    r"(?:critic/rewards/mean|timely/reward/mean):(-?inf|nan|-?\d+(?:\.\d+)?(?:e-?\d+)?)"
)
WALLCLOCK_RE = re.compile(r"(?:\d{4}-\d{2}-\d{2}|\b\d{2}-\d{2})[ T-](\d{2}):(\d{2}):\d{2}")
JSON_DECODE_RE = re.compile(r"line \d+ column \d+ \(char \d+\)")
EXCEPTION_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)?[A-Za-z]+(Error|Exception|Warning):")
TRACE_FRAME_PREFIXES = ("  File ", "    ", "\t")
CONTEXT_TOKEN_PATTERNS = (
    "context_overflow",
    "context overflow",
    "context length",
    "context window",
    "maximum context",
    "max context",
    "max_model_len",
    "maximum number of tokens",
    "max token",
    "max_tokens",
    "prompt too long",
    "input too long",
    "too many tokens",
)


def clean(line: str) -> str:
    return ANSI_RE.sub("", line.rstrip("\n"))


def traj_index(traj_id: str) -> int | None:
    head = traj_id.split("-", 1)[0]
    return int(head) if head.isdigit() else None


def repo_key(instance_id: str) -> str:
    base = instance_id.rsplit("-", 1)[0]
    return base.replace("__", "/")


def first_traj_id_in_line(line: str) -> str | None:
    for pattern in LINE_TID_PATTERNS:
        m = pattern.search(line)
        if m:
            return m.group(1).rstrip(",")
    return None


def _norm_exit(exit_reason: str | None) -> str:
    return "None" if exit_reason is None else str(exit_reason).strip().strip("'")


def _llm_error_code(exit_reason: str, lower: str) -> str | None:
    patterns = (
        r"LLM API error\s+(\d{3})",
        r"['\"]code['\"]\s*:\s*['\"]?(\d{3})",
        r"\bcode\s*[=:]\s*['\"]?(\d{3})",
        r"\bstatus(?:_code)?\s*[=:]\s*['\"]?(\d{3})",
        r"\bhttp\s*(\d{3})\b",
    )
    for pattern in patterns:
        m = re.search(pattern, exit_reason, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    if "internalservererror" in lower:
        return "500"
    if "badrequest" in lower or "bad request" in lower:
        return "400"
    if "ratelimit" in lower or "rate limit" in lower:
        return "429"
    if "timeout" in lower and "llm" in lower:
        return "408"
    return None


def exit_detail(exit_reason: str | None) -> str:
    raw = _norm_exit(exit_reason)
    lower = raw.lower()
    if raw in {"None", "", "null"}:
        return "none"
    if any(pattern in lower for pattern in CONTEXT_TOKEN_PATTERNS):
        return "context_or_token"
    if "connection error" in lower or "connectionerror" in lower:
        return "connection_error"
    if "infer_service_error" in lower:
        return "infer_service_error"
    if "internalservererror" in lower or "internal server error" in lower:
        return "internal_server_error"
    if "badgateway" in lower or "bad gateway" in lower:
        return "bad_gateway"
    if "timeout" in lower:
        return "timeout"
    if "rate limit" in lower or "ratelimit" in lower:
        return "rate_limit"
    return "none"


def exit_category(exit_reason: str | None) -> str:
    raw = _norm_exit(exit_reason)
    lower = raw.lower()

    if raw in {"None", "", "null"}:
        return "none"
    if lower == "env_done":
        return "env_done"

    if lower.startswith("fatal_error") or lower.startswith("fatal error"):
        return "fatal_error"
    if "env_timeout" in lower:
        return "env_timeout"
    if "tool_truncation" in lower:
        return "tool_truncation"
    if "max_format_errors" in lower or "format_error" in lower:
        return "format_error"
    if "no_code" in lower:
        return "no_code"
    if "max_turns" in lower:
        return "max_turns"
    if "max_steps" in lower:
        return "max_steps"
    if "max_trajectory_tokens" in lower or lower == "truncation" or " truncation" in lower:
        return "truncation"
    if lower == "timeout" or lower.startswith("timeout"):
        return "timeout"
    if lower == "context_overflow" or "context_overflow" in lower:
        return "context_overflow"

    is_llm = "llm_api_error" in lower or "llm api error" in lower or "custom_openai" in lower
    if is_llm:
        code = _llm_error_code(raw, lower)
        has_context_issue = any(pattern in lower for pattern in CONTEXT_TOKEN_PATTERNS)
        if code == "500":
            return "llm_500"
        if code == "502":
            return "llm_502"
        if code == "408":
            return "llm_408"
        if code == "429":
            return "llm_429"
        if code == "400":
            return "llm_400_context_or_token" if has_context_issue else "llm_400"
        if code and code.startswith("5"):
            return "llm_5xx_other"
        if has_context_issue:
            return "llm_400_context_or_token"
        return "llm_other"

    if any(pattern in lower for pattern in CONTEXT_TOKEN_PATTERNS):
        return "context_overflow"
    return "other"


def retry_class(exit_category_value: str, exit_detail_value: str) -> str:
    if exit_category_value in {"none", "env_done"}:
        return "normal"
    if exit_detail_value == "context_or_token":
        return "non_retryable_capacity"
    if exit_category_value in {
        "llm_400_context_or_token",
        "context_overflow",
        "truncation",
        "tool_truncation",
        "max_steps",
        "max_turns",
    }:
        return "non_retryable_limit"
    if exit_category_value in {"llm_500", "llm_502", "llm_408", "llm_429", "llm_5xx_other"}:
        return "retryable_transient"
    if exit_category_value in {"llm_400", "format_error", "no_code"}:
        return "non_retryable_format_or_request"
    return "inspect"


def is_llm_5xx(category: str) -> bool:
    return category in {"llm_500", "llm_502", "llm_5xx_other"}


def is_llm_error(category: str) -> bool:
    return category.startswith("llm_")


def find_window(lines: list[str], step: int) -> tuple[int, int, dict[str, Any]]:
    start = None
    prompt_count = None
    output_count = None
    metric = None
    metric_line = None

    for i, line in enumerate(lines):
        m = STEP_START_RE.search(line)
        if m and int(m.group(1)) == step:
            start = i
            prompt_count = int(m.group(2))
            break
    if start is None:
        raise SystemExit(f"Cannot find step {step} generate_sequences prompt start")

    end = len(lines) - 1
    for i in range(start + 1, len(lines)):
        m = OUTPUT_RE.search(lines[i])
        if m:
            end = i
            output_count = int(m.group(1))
            break

    for i in range(end, min(len(lines), end + 80)):
        m = METRIC_RE.search(lines[i])
        if m and int(m.group(1)) == step:
            metric = {"name": m.group(2), "value": m.group(3)}
            metric_line = i + 1
            break

    return start, end, {
        "start_line": start + 1,
        "end_line": end + 1,
        "prompt_count": prompt_count,
        "output_count": output_count,
        "metric": metric,
        "metric_line": metric_line,
    }


def parse_step(lines: list[str], start: int, end: int) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    reward_by_tid: dict[str, float] = {}
    retry_counts: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    retry_max_by_tid: dict[str, int] = collections.defaultdict(int)
    retry_lines: list[str] = []
    trajectory_counts: dict[str, int] = {}
    trajectory_fetch_retries: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    status_json_missing: collections.Counter[str] = collections.Counter()
    get_files_status_json: collections.Counter[str] = collections.Counter()
    empty_agent_log_tids: collections.Counter[str] = collections.Counter()

    for line_no in range(start, end + 1):
        line = lines[line_no]
        if "TaskStatus(" in line and "TaskResult(" in line:
            tm = TRAJ_RE.search(line)
            rm = TASK_RE.search(line)
            if tm and rm:
                tid = tm.group(1)
                idx = traj_index(tid)
                raw_exit = rm.group(4)
                category = exit_category(raw_exit)
                detail = exit_detail(raw_exit)
                sm = TASK_STATUS_RE.search(line)
                records[tid] = {
                    "traj_id": tid,
                    "traj_index": idx,
                    "instance_id": rm.group(1),
                    "repo": repo_key(rm.group(1)),
                    "turns": int(rm.group(2)),
                    "submitted": rm.group(3) == "True",
                    "exit_reason": raw_exit,
                    "exit_category": category,
                    "exit_detail": detail,
                    "retry_class": retry_class(category, detail),
                    "task_status": sm.group(1) if sm else "unknown",
                    "trajectory_count": None,
                    "status_line": line_no + 1,
                    "reward": None,
                }

        if "Reward 统计" in line:
            reward_by_tid.update(_reward_updates_from_line(line))

        if "[retry" in line and "LLM API error" in line:
            retry_lines.append(line)
            for retry_no, retry_limit, code in RETRY_RE.findall(line):
                retry_counts[code][int(retry_no)] += 1

        tm = TRAJ_SUCCESS_RE.search(line)
        if tm:
            trajectory_counts[tm.group(1)] = int(tm.group(2))

        tm = TRAJ_RETRY_RE.search(line)
        if tm:
            retry_no, _limit, tid, reason = tm.groups()
            trajectory_fetch_retries[tid][f"retry_{retry_no}"] += 1
            if reason:
                trajectory_fetch_retries[tid][reason[:120]] += 1

        if "split: cannot open '/output/status.json' for reading" in line:
            tid = first_traj_id_in_line(line)
            if tid:
                status_json_missing[tid] += 1

        gm = GET_FILES_STATUS_JSON_RE.search(line)
        if gm and "/output/status.json" in line:
            get_files_status_json[gm.group(1)] += 1

        if "files': [{'path': '/output/agent_log.log', 'content': ''}]" in line:
            tid = first_traj_id_in_line(line)
            if tid:
                empty_agent_log_tids[tid] += 1

    # Attribute retries after all final TaskResult trajectory ids are known.
    for line in retry_lines:
        nums = [int(retry_no) for retry_no, _limit, _code in RETRY_RE.findall(line)]
        if not nums:
            continue
        max_retry = max(nums)
        for tid in records.keys():
            if tid in line:
                retry_max_by_tid[tid] = max(retry_max_by_tid[tid], max_retry)

    for tid, reward in reward_by_tid.items():
        if tid in records:
            records[tid]["reward"] = reward
    for tid, count in trajectory_counts.items():
        if tid in records:
            records[tid]["trajectory_count"] = count
    return records, {
        "reward_lines": len(reward_by_tid),
        "retry_counts_by_code": {code: dict(counter) for code, counter in retry_counts.items()},
        "retry_total_by_code": {code: sum(counter.values()) for code, counter in retry_counts.items()},
        "retry_max_by_tid": dict(retry_max_by_tid),
        "trajectory_fetch_retry_tids": len(trajectory_fetch_retries),
        "trajectory_fetch_retry_examples": {
            tid: dict(counter) for tid, counter in list(trajectory_fetch_retries.items())[:20]
        },
        "status_json_missing_total": sum(status_json_missing.values()),
        "status_json_missing_tids": len(status_json_missing),
        "status_json_missing_examples": dict(status_json_missing.most_common(20)),
        "get_files_status_json_tids": len(get_files_status_json),
        "empty_agent_log_tids": len(empty_agent_log_tids),
        "empty_agent_log_examples": dict(empty_agent_log_tids.most_common(20)),
    }


def canonical_records(records: dict[str, dict[str, Any]], expected_unique: int | None) -> list[dict[str, Any]]:
    ordered = sorted(
        records.values(),
        key=lambda r: (r["traj_index"] if r["traj_index"] is not None else 10**9, r["traj_id"]),
    )
    out = []
    seen = set()
    for rec in ordered:
        inst = rec["instance_id"]
        if inst in seen:
            continue
        seen.add(inst)
        out.append(rec)
        if expected_unique is not None and len(out) >= expected_unique:
            break
    return out


def _reward_updates_from_line(line: str) -> dict[str, float]:
    updates: dict[str, float] = {}
    segments = REWARD_SEGMENT_RE.findall(line)
    if segments:
        for reward, body in segments:
            for tid, _passed, _total in REWARD_ITEM_RE.findall(body):
                updates[tid] = float(reward)
        return updates

    # Legacy fallback for older reward lines that do not expose bracketed
    # R=1/R=0 segments. The first R=0 marker separates pass from fail ids.
    one_segment = line.split("R=0.0", 1)[0]
    return {tid: 1.0 if tid in one_segment else 0.0 for tid, _passed, _total in REWARD_TID_RE.findall(line)}


def _new_pass_k_state(step: int, prompt_count: int, line_no: int) -> dict[str, Any]:
    return {
        "step": step,
        "start_line": line_no,
        "end_line": None,
        "prompt_count": prompt_count,
        "output_count": None,
        "records": {},
        "rewards": {},
    }


def _finalize_pass_k_state(state: dict[str, Any], max_k: int) -> dict[str, Any]:
    by_instance: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tid, rec in state["records"].items():
        rec["reward"] = state["rewards"].get(tid)
        by_instance[rec["instance_id"]].append(rec)

    bucket_counts = {f"C={k}": 0 for k in range(max_k + 1)}
    missing_reward_instances = 0
    incomplete_instances = 0
    overflow_instances = 0
    max_rollouts_seen = 0

    for items in by_instance.values():
        known_rewards = [r["reward"] for r in items if r.get("reward") is not None]
        pass_count = sum(1 for reward in known_rewards if reward == 1.0)
        missing_count = len(items) - len(known_rewards)
        max_rollouts_seen = max(max_rollouts_seen, len(items))
        if missing_count:
            missing_reward_instances += 1
        if len(items) < max_k:
            incomplete_instances += 1
        if pass_count > max_k:
            overflow_instances += 1
        bucket_counts[f"C={min(pass_count, max_k)}"] += 1

    row = {
        "step": state["step"],
        "complete_step": state.get("output_count") is not None,
        "start_line": state["start_line"],
        "end_line": state["end_line"],
        "prompt_count": state["prompt_count"],
        "output_count": state["output_count"],
        "task_result_count": len(state["records"]),
        "unique_instance_count": len(by_instance),
        "max_rollouts_seen": max_rollouts_seen,
        "missing_reward_instance_count": missing_reward_instances,
        "incomplete_instance_count": incomplete_instances,
        "overflow_instance_count": overflow_instances,
    }
    row.update(bucket_counts)
    return row


def _finalize_timely_pass_k_step(
    step: int,
    inst_map: dict[str, list[float]],
    max_k: int,
    *,
    start_line: int | None,
    end_line: int | None,
    metric_mean: float | None,
    expected_rollouts: int,
) -> dict[str, Any]:
    bucket_counts = {f"C={k}": 0 for k in range(max_k + 1)}
    incomplete_instances = 0
    overflow_instances = 0
    max_rollouts_seen = 0
    reward_1 = 0
    reward_count = 0

    for rewards in inst_map.values():
        pass_count = sum(1 for reward in rewards if reward == 1.0)
        reward_1 += pass_count
        reward_count += len(rewards)
        max_rollouts_seen = max(max_rollouts_seen, len(rewards))
        if len(rewards) < max_k:
            incomplete_instances += 1
        if pass_count > max_k:
            overflow_instances += 1
        bucket_counts[f"C={min(pass_count, max_k)}"] += 1

    row = {
        "step": step,
        "complete_step": reward_count == expected_rollouts,
        "start_line": start_line,
        "end_line": end_line,
        "prompt_count": expected_rollouts,
        "output_count": reward_count if reward_count == expected_rollouts else None,
        "task_result_count": reward_count,
        "unique_instance_count": len(inst_map),
        "max_rollouts_seen": max_rollouts_seen,
        "missing_reward_instance_count": 0,
        "incomplete_instance_count": incomplete_instances,
        "overflow_instance_count": overflow_instances,
        "reward_1": reward_1,
        "reward_mean": None if reward_count == 0 else reward_1 / reward_count,
        "metric_mean": metric_mean,
    }
    row.update(bucket_counts)
    return row


class ErrorStepCounts:
    __slots__ = ("api", "judge_calls", "judge_errors", "judge_json_errors", "judge_fallbacks", "judge_failures")

    def __init__(self) -> None:
        self.api: dict[str, int] = collections.defaultdict(int)
        self.judge_calls = 0
        self.judge_errors = 0
        self.judge_json_errors = 0
        self.judge_fallbacks = 0
        self.judge_failures = 0

    def merge(self, other: "ErrorStepCounts") -> None:
        for code, count in other.api.items():
            self.api[code] += count
        self.judge_calls += other.judge_calls
        self.judge_errors += other.judge_errors
        self.judge_json_errors += other.judge_json_errors
        self.judge_fallbacks += other.judge_fallbacks
        self.judge_failures += other.judge_failures

    def total_errors(self) -> int:
        return sum(self.api.values()) + self.judge_errors + self.judge_fallbacks + self.judge_failures


def repeat_multiplier(line: str) -> int:
    match = RAY_REPEAT_RE.search(line)
    return int(match.group(1)) if match else 1


def strip_error_prefix(line: str) -> str:
    return RAY_PREFIX_RE.sub("", ANSI_RE.sub("", line.rstrip("\n")))


def is_json_exception(text: str) -> bool:
    return "JSONDecodeError" in text or bool(JSON_DECODE_RE.search(text))


def parse_error_reward(value: str | None) -> float | str | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return value


def error_step_row(
    step: int | None,
    counts: ErrorStepCounts,
    reward_mean: float | str | None,
    start_time: str | None,
    api_codes: list[str],
    *,
    partial: bool,
) -> dict[str, Any]:
    api_errors = {code: counts.api.get(code, 0) for code in api_codes if counts.api.get(code, 0)}
    return {
        "step": step,
        "partial": partial,
        "reward_mean": reward_mean,
        "api_errors": api_errors,
        "judge_calls": counts.judge_calls,
        "judge_errors": counts.judge_errors,
        "judge_json_errors": counts.judge_json_errors,
        "judge_fallbacks": counts.judge_fallbacks,
        "judge_failures": counts.judge_failures,
        "total_errors": counts.total_errors(),
        "start_time": start_time or "-",
    }


def analyze_error_monitor(log_path: Path) -> dict[str, Any]:
    per_step: dict[int | None, ErrorStepCounts] = collections.defaultdict(ErrorStepCounts)
    reward_mean_by_step: dict[int, float | str | None] = {}
    start_time_by_step: dict[int | None, str] = {}
    seen_steps: list[int] = []
    api_codes: set[str] = set()

    current = ErrorStepCounts()
    current_start_time: str | None = None
    open_tracebacks: dict[str, list[Any]] = {}

    def close_traceback(pid: str) -> None:
        multiplier, last_line = open_tracebacks.pop(pid)
        cleaned = RAY_REPEAT_RE.sub("", str(last_line)).strip() if last_line else ""
        if cleaned and is_json_exception(cleaned):
            current.judge_json_errors += multiplier

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            multiplier = repeat_multiplier(raw_line)
            line = strip_error_prefix(raw_line)
            pid_match = re.search(r"pid=(\d+)", raw_line)
            pid = pid_match.group(1) if pid_match else "?"

            if current_start_time is None:
                time_match = WALLCLOCK_RE.search(line)
                if time_match:
                    current_start_time = f"{time_match.group(1)}:{time_match.group(2)}"

            for code_match in API_ERROR_CODE_RE.finditer(line):
                code = code_match.group(1)
                api_codes.add(code)
                current.api[code] += multiplier

            if "[judge] Error: Traceback" in line:
                current.judge_errors += multiplier
                open_tracebacks[pid] = [multiplier, ""]
            elif pid in open_tracebacks:
                stripped = line.strip()
                if stripped == "" or "|INFO|" in line or "|ERROR|" in line or "|WARNING|" in line:
                    close_traceback(pid)
                else:
                    candidate = line.rstrip("\n")
                    if (
                        not candidate.startswith(TRACE_FRAME_PREFIXES)
                        and not re.match(r"^[~^ ]+$", candidate)
                        and "During handling" not in candidate
                        and "The above exception" not in candidate
                        and EXCEPTION_LINE_RE.match(candidate)
                    ):
                        open_tracebacks[pid][1] = RAY_REPEAT_RE.sub("", candidate).strip()

            if "Fall back to yibuapi" in line:
                current.judge_fallbacks += multiplier
            if "[judge] Result" in line:
                current.judge_calls += multiplier
                if "'judge_succeed': False" in line:
                    current.judge_failures += multiplier

            step_match = GLOBAL_STEP_RE.search(line)
            if step_match:
                step = int(step_match.group(1))
                reward_match = ERROR_REWARD_MEAN_RE.search(line)
                if reward_match:
                    reward_mean_by_step[step] = parse_error_reward(reward_match.group(1))
                per_step[step].merge(current)
                start_time_by_step[step] = current_start_time or "-"
                seen_steps.append(step)
                current = ErrorStepCounts()
                current_start_time = None

    for pid in list(open_tracebacks):
        close_traceback(pid)

    if current.total_errors():
        per_step[None].merge(current)
        start_time_by_step[None] = current_start_time or "-"

    steps = sorted(set(seen_steps))
    ordered_codes = sorted(api_codes, key=int)
    rows = [
        error_step_row(
            step,
            per_step[step],
            reward_mean_by_step.get(step),
            start_time_by_step.get(step),
            ordered_codes,
            partial=False,
        )
        for step in steps
    ]

    tail_row = None
    if None in per_step and per_step[None].total_errors():
        tail_row = error_step_row(
            None,
            per_step[None],
            None,
            start_time_by_step.get(None),
            ordered_codes,
            partial=True,
        )

    totals = ErrorStepCounts()
    for step in steps:
        totals.merge(per_step[step])
    if tail_row is not None:
        totals.merge(per_step[None])

    return {
        "api_codes": ordered_codes,
        "steps": len(steps),
        "step_min": steps[0] if steps else None,
        "step_max": steps[-1] if steps else None,
        "rows": rows,
        "tail": tail_row,
        "totals": error_step_row(None, totals, None, None, ordered_codes, partial=False),
        "counting_notes": {
            "api_errors": "Counts occurrences of 'LLM API error <code>' with Ray repeated-line expansion.",
            "step_attribution": "Events since the previous training/global_step boundary are attributed to the completed step.",
            "judge_errors": "judge_errors counts '[judge] Error: Traceback'; judge_json_errors is its JSONDecodeError subset.",
        },
    }

def pass_k_distribution_rows_timely(log_path: Path, max_k: int = 8) -> list[dict[str, Any]]:
    """Parse Timely coder_black_box_wrapper logs without generate_sequences markers."""
    import bisect

    traj_to_instance: dict[str, str] = {}
    rewards: list[tuple[int, str, float]] = []
    metrics: list[dict[str, Any]] = []
    process_counts: collections.Counter[tuple[int, int, str]] = collections.Counter()

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = clean(raw_line)

            pm = TIMELY_PROCESS_RE.search(line)
            if pm:
                process_counts[(int(pm.group(1)), int(pm.group(2)), pm.group(3))] += 1

            refined = TIMELY_REFINED_SAMPLE_RE.search(line)
            if refined:
                traj_to_instance[refined.group(1)] = refined.group(2)

            if "trajectory_id='" in line:
                tm = TIMELY_TRAJ_RE.search(line)
                if tm:
                    instance_id = None
                    for pattern in TIMELY_INSTANCE_PATTERNS:
                        im = pattern.search(line)
                        if im:
                            instance_id = im.group(1)
                            break
                    if instance_id:
                        traj_to_instance[tm.group(1)] = instance_id

            if "Reward 统计" in line:
                for tid, reward in _reward_updates_from_line(line).items():
                    rewards.append((line_no, tid, reward))

            if "timely/reward/mean" in line:
                mm = TIMELY_METRIC_RE.search(line)
                if mm:
                    metrics.append({"line": line_no, "step": int(mm.group(1)), "mean": float(mm.group(2))})

    if not rewards or not metrics:
        return []

    metric_lines = [metric["line"] for metric in metrics]
    rows_by_step: dict[int, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    step_start_line: dict[int, int] = {}
    step_end_line: dict[int, int] = {}
    expected_rollouts_by_step: dict[int, int] = {}
    metric_mean_by_step = {metric["step"]: metric["mean"] for metric in metrics}

    common_batch_size = 256
    if process_counts:
        batch_sizes = [count for _key, count in sorted(process_counts.items())]
        common_batch_size = max(set(batch_sizes), key=batch_sizes.count)

    for line_no, tid, reward in rewards:
        metric_idx = bisect.bisect_left(metric_lines, line_no)
        if metric_idx < len(metrics):
            step = metrics[metric_idx]["step"]
            step_end_line[step] = metrics[metric_idx]["line"]
            expected_rollouts_by_step[step] = common_batch_size
        else:
            step = metrics[-1]["step"] + 1
            expected_rollouts_by_step[step] = common_batch_size
        step_start_line.setdefault(step, line_no)
        instance_id = traj_to_instance.get(tid, f"UNKNOWN::{tid}")
        rows_by_step[step][instance_id].append(reward)

    return [
        _finalize_timely_pass_k_step(
            step,
            rows_by_step[step],
            max_k,
            start_line=step_start_line.get(step),
            end_line=step_end_line.get(step),
            metric_mean=metric_mean_by_step.get(step),
            expected_rollouts=expected_rollouts_by_step.get(step, common_batch_size),
        )
        for step in sorted(rows_by_step)
    ]


def pass_k_distribution_rows(log_path: Path, max_k: int = 8, mode: str = "auto") -> list[dict[str, Any]]:
    if mode == "timely":
        return pass_k_distribution_rows_timely(log_path, max_k=max_k)

    rows: list[dict[str, Any]] = []
    state: dict[str, Any] | None = None

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = clean(raw_line)
            sm = STEP_START_RE.search(line)
            if sm:
                if state is not None and state["records"]:
                    state["end_line"] = line_no - 1
                    rows.append(_finalize_pass_k_state(state, max_k))
                state = _new_pass_k_state(int(sm.group(1)), int(sm.group(2)), line_no)
                continue

            if state is None:
                continue

            if "TaskStatus(" in line and "TaskResult(" in line:
                tm = TRAJ_RE.search(line)
                rm = TASK_RE.search(line)
                if tm and rm:
                    tid = tm.group(1)
                    state["records"][tid] = {
                        "traj_id": tid,
                        "instance_id": rm.group(1),
                    }

            if "Reward 统计" in line:
                state["rewards"].update(_reward_updates_from_line(line))

            om = OUTPUT_RE.search(line)
            if om:
                state["output_count"] = int(om.group(1))
                state["end_line"] = line_no
                rows.append(_finalize_pass_k_state(state, max_k))
                state = None

    if state is not None and state["records"]:
        rows.append(_finalize_pass_k_state(state, max_k))
    if not rows and mode == "auto":
        return pass_k_distribution_rows_timely(log_path, max_k=max_k)
    return rows


def write_pass_k_csv(rows: list[dict[str, Any]], csv_path: Path, max_k: int) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "start_line",
        "end_line",
        "prompt_count",
        "output_count",
        "task_result_count",
        "unique_instance_count",
        "max_rollouts_seen",
        "missing_reward_instance_count",
        "incomplete_instance_count",
        "overflow_instance_count",
        "complete_step",
        "reward_1",
        "reward_mean",
        "metric_mean",
        *[f"C={k}" for k in range(max_k + 1)],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_pass_k_svg(rows: list[dict[str, Any]], output_path: Path, max_k: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    colors = [
        "#D7DBE7",
        "#FFEDDE",
        "#FFBDA1",
        "#FFE15B",
        "#D8ECBD",
        "#A3D576",
        "#A3BEFA",
        "#5477C4",
        "#8A3A6F",
    ]
    totals = [sum(int(row.get(f"C={k}", 0)) for k in range(max_k + 1)) for row in rows]
    max_total = max(totals) if totals else 1
    pass_sums = [sum(k * int(row.get(f"C={k}", 0)) for k in range(max_k + 1)) for row in rows]
    avg_passes = [passed / total if total else 0.0 for passed, total in zip(pass_sums, totals)]
    missing_counts = [int(row.get("missing_reward_instance_count", 0) or 0) for row in rows]
    incomplete_counts = [int(row.get("incomplete_instance_count", 0) or 0) for row in rows]
    incomplete_output_steps = [str(row["step"]) for row in rows if not row.get("output_count")]

    width = max(1280, min(2600, 56 * len(rows) + 380))
    height = 720
    left, right, top, bottom = 84, 96, 132, 86
    plot_w = width - left - right
    plot_h = 360
    quality_top = top + plot_h + 74
    quality_h = 58
    step_slot = plot_w / max(1, len(rows))
    bar_w = max(5, min(30, step_slot * 0.58))

    def sx_center(i: int) -> float:
        return left + step_slot * i + step_slot / 2

    def sx_bar(i: int) -> float:
        return sx_center(i) - bar_w / 2

    def sy_count(value: float) -> float:
        return top + plot_h - (value / max_total) * plot_h

    def sy_avg(value: float) -> float:
        return top + plot_h - (value / max(1, max_k)) * plot_h

    def quality_width(value: int) -> float:
        return min(bar_w, (value / max_total) * bar_w)

    best_i = max(range(len(avg_passes)), key=lambda i: avg_passes[i]) if avg_passes else 0
    worst_i = min(range(len(avg_passes)), key=lambda i: avg_passes[i]) if avg_passes else 0
    best = rows[best_i] if rows else {}
    worst = rows[worst_i] if rows else {}
    final_note = (
        f"Step {', '.join(incomplete_output_steps)} lacks output_count; treat the tail as incomplete."
        if incomplete_output_steps else
        "All plotted steps have an output boundary."
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FCFCFD"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#1F2430}.title{font-size:19px;font-weight:700}.subtitle{font-size:12px;fill:#6F768A}.muted{fill:#6F768A;font-size:12px}.tick{fill:#6F768A;font-size:11px}.legend{font-size:11px}.mono{font-family:Consolas,Menlo,monospace}.small{font-size:10px}.label{font-size:10px;font-weight:600}</style>',
        f'<text class="title" x="{left}" y="32">Pass-count distribution per step</text>',
        f'<text class="subtitle" x="{left}" y="54">Buckets C=0..{max_k} count how many successful rollouts each instance has; line shows Average pass / {max_k}. {html.escape(final_note)}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#FFFFFF" stroke="#EEF0F5"/>',
        f'<text class="muted" x="{left}" y="{top - 18}">Instance count by bucket</text>',
        f'<text class="muted" x="{width - right + 54}" y="{top - 18}" text-anchor="middle">Average pass / {max_k}</text>',
    ]

    for tick in range(0, 5):
        value = round(max_total * tick / 5)
        y = sy_count(value)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#E6E8F0" stroke-width="1"/>')
        parts.append(f'<text class="tick" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{value}</text>')
    for tick in range(0, max_k + 1, max(1, max_k // 4)):
        y = sy_avg(tick)
        parts.append(f'<text class="tick mono" x="{width - right + 10}" y="{y + 4:.1f}">{tick}</text>')

    for i, row in enumerate(rows):
        bottom_value = 0
        x = sx_bar(i)
        for k in range(max_k + 1):
            value = int(row.get(f"C={k}", 0))
            if value <= 0:
                continue
            y = sy_count(bottom_value + value)
            h = (value / max_total) * plot_h
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{h:.2f}" '
                f'fill="{colors[k % len(colors)]}" stroke="#FFFFFF" stroke-width="0.45">'
                f'<title>step {row["step"]}, C={k}: {value}</title></rect>'
            )
            if value >= 3 and h >= 18:
                text_color = "#FFFFFF" if k >= max(6, max_k - 2) else "#1F2430"
                parts.append(
                    f'<text class="label mono" x="{x + bar_w / 2:.1f}" y="{y + h / 2 + 3:.1f}" '
                    f'text-anchor="middle" fill="{text_color}">{value}</text>'
                )
            bottom_value += value

    avg_points = [(sx_center(i), sy_avg(avg)) for i, avg in enumerate(avg_passes)]
    if avg_points:
        point_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y in avg_points)
        parts.append(f'<polyline points="{point_attr}" fill="none" stroke="#1F2430" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>')
        for i, (x, y) in enumerate(avg_points):
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#FFFFFF" stroke="#1F2430" stroke-width="1.8"><title>step {rows[i]["step"]}, avg pass: {avg_passes[i]:.2f}/{max_k}</title></circle>')
            if len(rows) <= 14:
                parts.append(f'<text class="small mono" x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle">{avg_passes[i]:.1f}</text>')

    if rows:
        callout_x = min(width - right - 245, sx_center(best_i) + 18)
        callout_y = max(top + 22, sy_avg(avg_passes[best_i]) - 54)
        parts.extend([
            f'<line x1="{sx_center(best_i):.1f}" y1="{sy_avg(avg_passes[best_i]):.1f}" x2="{callout_x:.1f}" y2="{callout_y + 20:.1f}" stroke="#464C55" stroke-width="1" stroke-dasharray="3 3"/>',
            f'<rect x="{callout_x:.1f}" y="{callout_y:.1f}" width="238" height="44" rx="6" fill="#FFFFFF" stroke="#D7DBE7"/>',
            f'<text class="small" x="{callout_x + 10:.1f}" y="{callout_y + 17:.1f}">best step: {html.escape(str(best["step"]))} avg {avg_passes[best_i]:.2f}/{max_k}</text>',
            f'<text class="small" x="{callout_x + 10:.1f}" y="{callout_y + 34:.1f}">worst step: {html.escape(str(worst["step"]))} avg {avg_passes[worst_i]:.2f}/{max_k}</text>',
        ])

    tick_every = max(1, len(rows) // 12)
    for i, row in enumerate(rows):
        if i % tick_every == 0 or i == len(rows) - 1:
            x = sx_center(i)
            parts.append(f'<text class="tick mono" x="{x:.1f}" y="{top + plot_h + 24}" text-anchor="middle">{html.escape(str(row["step"]))}</text>')

    parts.extend([
        f'<line x1="{left}" x2="{left}" y1="{top}" y2="{top + plot_h}" stroke="#D7DBE7"/>',
        f'<line x1="{width - right}" x2="{width - right}" y1="{top}" y2="{top + plot_h}" stroke="#D7DBE7"/>',
        f'<line x1="{left}" x2="{width - right}" y1="{top + plot_h}" y2="{top + plot_h}" stroke="#D7DBE7"/>',
        f'<text class="muted" x="{width / 2:.1f}" y="{height - 14}" text-anchor="middle">Step</text>',
        f'<text class="muted" x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})">Instance count</text>',
    ])

    legend_x = width - right - (max_k + 1) * 64
    legend_y = 86
    legend_x = max(left, legend_x)
    for k in range(max_k + 1):
        x = legend_x + k * 64
        parts.append(f'<rect x="{x}" y="{legend_y - 10}" width="13" height="10" fill="{colors[k % len(colors)]}" stroke="#FFFFFF"/>')
        parts.append(f'<text class="legend" x="{x + 18}" y="{legend_y - 1}">C={k}</text>')
    parts.append(f'<line x1="{legend_x}" x2="{legend_x + 74}" y1="{legend_y + 18}" y2="{legend_y + 18}" stroke="#1F2430" stroke-width="2.2"/>')
    parts.append(f'<circle cx="{legend_x + 37}" cy="{legend_y + 18}" r="4" fill="#FFFFFF" stroke="#1F2430" stroke-width="1.6"/>')
    parts.append(f'<text class="legend" x="{legend_x + 84}" y="{legend_y + 22}">Average pass / {max_k}</text>')

    parts.extend([
        f'<rect x="{left}" y="{quality_top}" width="{plot_w}" height="{quality_h}" fill="#FFFFFF" stroke="#EEF0F5"/>',
        f'<text class="muted" x="{left}" y="{quality_top - 14}">Data completeness</text>',
        f'<text class="small" x="{left}" y="{quality_top + 18}">missing reward instances</text>',
        f'<text class="small" x="{left}" y="{quality_top + 44}">incomplete rollout groups</text>',
    ])
    quality_label_w = 150
    for i, row in enumerate(rows):
        cx = sx_center(i)
        x = cx - bar_w / 2
        missing_h = min(18, max(2, missing_counts[i] / max_total * 18)) if missing_counts[i] else 0
        incomplete_h = min(18, max(2, incomplete_counts[i] / max_total * 18)) if incomplete_counts[i] else 0
        if missing_counts[i]:
            parts.append(f'<rect x="{x:.1f}" y="{quality_top + 10 + (18 - missing_h):.1f}" width="{quality_width(missing_counts[i]):.1f}" height="{missing_h:.1f}" fill="#CC6F47"><title>step {row["step"]}, missing reward instances: {missing_counts[i]}</title></rect>')
        if incomplete_counts[i]:
            parts.append(f'<rect x="{x:.1f}" y="{quality_top + 36 + (18 - incomplete_h):.1f}" width="{quality_width(incomplete_counts[i]):.1f}" height="{incomplete_h:.1f}" fill="#7A828F"><title>step {row["step"]}, incomplete instance groups: {incomplete_counts[i]}</title></rect>')
        if not row.get("output_count"):
            parts.append(f'<text class="small" x="{cx:.1f}" y="{quality_top + quality_h + 15}" text-anchor="middle" fill="#CC6F47">tail</text>')

    parts.extend([
        f'<rect x="{left + quality_label_w}" y="{height - 48}" width="12" height="8" fill="#CC6F47"/>',
        f'<text class="small" x="{left + quality_label_w + 18}" y="{height - 40}">missing reward</text>',
        f'<rect x="{left + quality_label_w + 128}" y="{height - 48}" width="12" height="8" fill="#7A828F"/>',
        f'<text class="small" x="{left + quality_label_w + 146}" y="{height - 40}">incomplete groups</text>',
    ])

    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def plot_pass_k_distribution(rows: list[dict[str, Any]], output_path: Path, max_k: int) -> None:
    if output_path.suffix.lower() == ".svg":
        write_pass_k_svg(rows, output_path, max_k)
        return

    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mtick
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required for PNG output; use --plot-output with a .svg suffix instead") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [int(row["step"]) for row in rows]
    bucket_labels = [f"C{k}" for k in range(max_k + 1)]
    bucket_keys = [f"C={k}" for k in range(max_k + 1)]
    bucket_matrix = [[int(row.get(key, 0)) for row in rows] for key in bucket_keys]
    totals = [sum(bucket_matrix[k][i] for k in range(max_k + 1)) for i in range(len(rows))]
    partial_steps = {int(row["step"]) for row in rows if str(row.get("complete_step", "")).lower() == "false"}
    incomplete = [int(row.get("incomplete_instance_count") or 0) for row in rows]
    reward_mean = []
    for row in rows:
        value = row.get("reward_mean")
        if value in (None, ""):
            unique_count = int(row.get("unique_instance_count") or 0)
            value = 0.0 if not unique_count else sum(k * int(row.get(f"C={k}", 0)) for k in range(max_k + 1)) / (unique_count * max_k)
        reward_mean.append(float(value))

    expected_instances = max(totals) if totals else 0
    complete_rewards = [int(row.get("task_result_count") or 0) for row in rows if str(row.get("complete_step", "")).lower() != "false"]
    expected_rewards = max(set(complete_rewards), key=complete_rewards.count) if complete_rewards else expected_instances * max_k
    full_steps = sum(1 for row in rows if str(row.get("complete_step", "")).lower() != "false")
    partial_count = len(rows) - full_steps
    total_rewards = sum(int(row.get("task_result_count") or 0) for row in rows)

    colors = [
        "#BE1E22",  # C0
        "#E5634A",
        "#F4A45F",
        "#E8C358",
        "#8BC34A",
        "#4CAF73",
        "#2F9E89",
        "#477F9F",
        "#2450D4",  # C8
    ]
    if len(colors) < max_k + 1:
        colors.extend(plt.cm.tab20.colors[: max_k + 1 - len(colors)])

    fig_width = max(13, min(34, 0.54 * max(1, len(rows)) + 6.5))
    fig_height = 8.8 if len(rows) <= 28 else 9.4
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor="#FFFFFF")
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[3.15, 1.7], hspace=0.26)
    ax = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1])

    bottoms = [0] * len(rows)
    for k, key in enumerate(bucket_keys):
        values = [int(row.get(key, 0)) for row in rows]
        bars = ax.bar(
            steps,
            values,
            bottom=bottoms,
            color=colors[k % len(colors)],
            edgecolor="#FFFFFF",
            linewidth=0.55,
            width=0.68,
            label=bucket_labels[k],
        )
        for bar, step in zip(bars, steps):
            if step in partial_steps:
                bar.set_hatch("///")
                bar.set_linewidth(0.65)
                bar.set_edgecolor("#F5F7FB")
        bottoms = [base + value for base, value in zip(bottoms, values)]

    ax2 = ax.twinx()
    ax2.plot(
        steps,
        reward_mean,
        color="#111827",
        marker="o",
        markersize=4.0,
        linewidth=2.0,
        label="reward mean",
        zorder=6,
    )
    if any(incomplete):
        xs = [step for step, value in zip(steps, incomplete) if value]
        ys = [reward_mean[i] for i, value in enumerate(incomplete) if value]
        ax2.scatter(xs, ys, color="#B91C1C", marker="x", s=44, linewidths=1.7, label="incomplete", zorder=7)
    ax2.set_ylim(0, 1.0)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
    ax2.set_ylabel("Reward mean", color="#374151", fontsize=9, rotation=270, labelpad=17)
    ax2.tick_params(axis="y", colors="#4B5563", labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#E5E7EB")

    ax.set_ylim(0, max(max(totals, default=0), expected_instances, 1) * 1.08)
    ax.set_xlim(min(steps) - 0.55, max(steps) + 0.55)
    ax.set_ylabel("Instance count", color="#374151", fontsize=9)
    ax.set_xlabel("Training step", color="#374151", fontsize=9, labelpad=10)
    ax.grid(axis="y", color="#E8EBF2", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(axis="both", colors="#4B5563", labelsize=8)
    ax.set_xticks(steps)
    if len(steps) > 35:
        ax.set_xticklabels([str(step) if i % 2 == 0 else "" for i, step in enumerate(steps)])

    for step in partial_steps:
        idx = steps.index(step)
        ax.text(step, totals[idx] + 0.6, "partial", ha="center", va="bottom", color="#B45309", fontsize=7)

    fig.suptitle("Pass-count distribution per training step", fontsize=13, fontweight="bold", color="#111827", y=0.975)
    fig.text(
        0.5,
        0.941,
        f"C = number of passed rollouts per instance; expected full step = {expected_instances} instances x {max_k} rollouts = {expected_rewards} rewards",
        ha="center",
        va="center",
        color="#6B7280",
        fontsize=8.5,
    )

    legend_handles = [Patch(facecolor=colors[k % len(colors)], edgecolor="none", label=bucket_labels[k]) for k in range(max_k + 1)]
    legend_handles.append(Line2D([0], [0], color="#111827", marker="o", linewidth=2.0, markersize=3.5, label="reward mean"))
    if partial_steps:
        legend_handles.append(Patch(facecolor="#FFFFFF", edgecolor="#9CA3AF", hatch="///", label="partial"))
    if any(incomplete):
        legend_handles.append(Line2D([0], [0], color="#B91C1C", marker="x", linestyle="None", markersize=6, label="incomplete"))
    ax.legend(
        handles=legend_handles,
        ncol=min(len(legend_handles), 12),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        frameon=False,
        fontsize=8,
        handlelength=1.5,
        columnspacing=1.4,
    )

    heat_cmap = LinearSegmentedColormap.from_list("bucket_heat", ["#F36C6C", "#F7D86A", "#49D17D"])
    max_heat = max((max(row) for row in bucket_matrix if row), default=1)
    image = ax_heat.imshow(bucket_matrix, aspect="auto", cmap=heat_cmap, vmin=0, vmax=max_heat)
    ax_heat.set_yticks(range(max_k + 1))
    ax_heat.set_yticklabels(bucket_labels, fontsize=8, color="#374151")
    ax_heat.set_xticks(range(len(steps)))
    ax_heat.set_xticklabels([str(step) for step in steps], fontsize=8, color="#4B5563")
    ax_heat.tick_params(axis="both", length=0)
    ax_heat.set_title("Bucket share heatmap (numbers are instance counts)", loc="left", fontsize=8.5, color="#6B7280", pad=10)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    ax_heat.set_xticks([i - 0.5 for i in range(1, len(steps))], minor=True)
    ax_heat.set_yticks([i - 0.5 for i in range(1, max_k + 1)], minor=True)
    ax_heat.grid(which="minor", color="#FFFFFF", linewidth=0.8)
    ax_heat.tick_params(which="minor", bottom=False, left=False)
    for y, row_values in enumerate(bucket_matrix):
        for x, value in enumerate(row_values):
            if value:
                color = "#111827" if value < max_heat * 0.72 else "#FFFFFF"
                ax_heat.text(x, y, str(value), ha="center", va="center", fontsize=7.5, color=color)

    footer = (
        f"Parsed from reward-stat lines, bounded by timely/reward/mean metrics. "
        f"Full steps={full_steps}, partial/incomplete={partial_count}, total rewards={total_rewards}. "
        f"PNG: {output_path.name}"
    )
    fig.text(0.055, 0.035, footer, ha="left", va="center", color="#6B7280", fontsize=8)

    fig.subplots_adjust(left=0.055, right=0.945, top=0.885, bottom=0.095)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _format_report_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _html_cell(value: Any, tag: str = "td") -> str:
    return f"<{tag}>{html.escape(_format_report_value(value))}</{tag}>"


def _html_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]], empty_message: str) -> str:
    if not rows:
        return f'<p class="muted">{html.escape(empty_message)}</p>'
    header = "".join(_html_cell(label, "th") for _, label in columns)
    body_rows = []
    for row in rows:
        cells = "".join(_html_cell(row.get(key)) for key, _ in columns)
        body_rows.append(f"<tr>{cells}</tr>")
    return "<div class=\"table-wrap\"><table><thead><tr>" + header + "</tr></thead><tbody>" + "".join(body_rows) + "</tbody></table></div>"


def _relative_report_link(report_path: Path, artifact: str | None) -> str | None:
    if not artifact:
        return None
    artifact_path = Path(artifact)
    try:
        return artifact_path.resolve().relative_to(report_path.parent.resolve()).as_posix()
    except ValueError:
        return artifact_path.as_posix()


def _chart_html(report_path: Path, plot_path_text: str | None) -> str:
    if not plot_path_text:
        return '<p class="muted">No chart path was requested. Pass <code>--plot-output report.svg</code> to include the pass-count chart.</p>'
    plot_path = Path(plot_path_text)
    if plot_path.suffix.lower() == ".svg" and plot_path.exists():
        return '<div class="chart-inline">' + plot_path.read_text(encoding="utf-8", errors="replace") + "</div>"
    link = _relative_report_link(report_path, plot_path_text) or plot_path_text
    return f'<img class="chart-img" src="{html.escape(link)}" alt="Pass-count chart">'


def write_html_report(payload: dict[str, Any], report_path: Path, max_k: int) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = payload.get("rows", [])
    error_monitor = payload.get("error_monitor") or {}
    error_rows = error_monitor.get("rows", [])
    api_codes = list(error_monitor.get("api_codes", []))

    complete_steps = sum(1 for row in rows if row.get("complete_step"))
    partial_steps = len(rows) - complete_steps
    total_rewards = sum(int(row.get("task_result_count") or 0) for row in rows)
    total_passed = sum(int(row.get("reward_1") or 0) for row in rows)
    overall_reward_mean = None if total_rewards == 0 else total_passed / total_rewards

    pass_columns = [
        ("step", "step"),
        ("reward_1", "reward_1"),
        ("reward_mean", "reward_mean"),
        ("metric_mean", "metric_mean"),
        ("task_result_count", "results"),
        ("unique_instance_count", "instances"),
        ("missing_reward_instance_count", "missing"),
        ("incomplete_instance_count", "incomplete"),
        ("overflow_instance_count", "overflow"),
        ("complete_step", "complete"),
    ] + [(f"C={k}", f"C={k}") for k in range(max_k + 1)]

    normalized_error_rows = []
    for row in error_rows:
        out = dict(row)
        api_errors = row.get("api_errors") or {}
        for code in api_codes:
            out[f"api_{code}"] = api_errors.get(code, 0)
        normalized_error_rows.append(out)
    error_columns = [
        ("step", "step"),
        ("reward_mean", "reward_mean"),
    ] + [(f"api_{code}", f"api_{code}") for code in api_codes] + [
        ("judge_calls", "judge_calls"),
        ("judge_errors", "judge_errors"),
        ("judge_json_errors", "judge_json_errors"),
        ("judge_fallbacks", "judge_fallbacks"),
        ("judge_failures", "judge_failures"),
        ("total_errors", "total_errors"),
    ]

    artifact_links = []
    for label, key in (("CSV", "csv"), ("Plot", "plot")):
        link = _relative_report_link(report_path, payload.get(key))
        if link:
            artifact_links.append(f'<a href="{html.escape(link)}">{html.escape(label)}</a>')
    artifacts_html = " | ".join(artifact_links) if artifact_links else '<span class="muted">No external artifacts requested.</span>'

    html_text = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RL Log Analysis Report</title>
<style>
:root {{ color-scheme: light; --bg: #f6f7f9; --panel: #ffffff; --ink: #18202f; --muted: #667085; --line: #d9dee8; --accent: #1f7a8c; --warn: #b45309; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; color: var(--ink); background: var(--bg); }}
main {{ max-width: 1440px; margin: 0 auto; padding: 28px; }}
h1 {{ margin: 0 0 6px; font-size: 28px; font-weight: 700; letter-spacing: 0; }}
h2 {{ margin: 0 0 14px; font-size: 18px; letter-spacing: 0; }}
section {{ margin-top: 22px; padding: 20px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }}
.summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-top: 18px; }}
.metric {{ padding: 14px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfe; }}
.metric .label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
.metric .value {{ margin-top: 5px; font-size: 23px; font-weight: 700; }}
.table-wrap {{ width: 100%; overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }}
table {{ width: 100%; border-collapse: collapse; min-width: 980px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }}
th:first-child, td:first-child {{ text-align: left; position: sticky; left: 0; background: inherit; }}
th {{ background: #eef2f6; color: #344054; font-size: 12px; font-weight: 700; }}
tbody tr:nth-child(even) {{ background: #fbfcfe; }}
.muted {{ color: var(--muted); }}
.links {{ margin-top: 10px; }}
a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
.chart-inline {{ width: 100%; overflow-x: auto; }}
.chart-inline svg {{ max-width: 100%; height: auto; }}
.chart-img {{ max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; }}
code {{ padding: 1px 4px; border-radius: 4px; background: #eef2f6; }}
</style>
</head>
<body>
<main>
<header>
<h1>RL Log Analysis Report</h1>
<div class="muted">{html.escape(str(payload.get("step_min")))} to {html.escape(str(payload.get("step_max")))} - generated from training reward logs</div>
<div class="links">Artifacts: {artifacts_html}</div>
</header>
<section>
<h2>Training Summary</h2>
<div class="summary-grid">
<div class="metric"><div class="label">steps</div><div class="value">{_format_report_value(payload.get("steps"))}</div></div>
<div class="metric"><div class="label">step range</div><div class="value">{_format_report_value(payload.get("step_min"))}-{_format_report_value(payload.get("step_max"))}</div></div>
<div class="metric"><div class="label">complete steps</div><div class="value">{complete_steps}</div></div>
<div class="metric"><div class="label">partial steps</div><div class="value">{partial_steps}</div></div>
<div class="metric"><div class="label">reward=1</div><div class="value">{total_passed}</div></div>
<div class="metric"><div class="label">reward mean</div><div class="value">{_format_report_value(overall_reward_mean)}</div></div>
</div>
</section>
<section>
<h2>Pass-Count Chart</h2>
{_chart_html(report_path, payload.get("plot"))}
</section>
<section>
<h2>Pass-Count Distribution</h2>
{_html_table(rows, pass_columns, "No pass-count rows were parsed.")}
</section>
<section>
<h2>Per-Step Error Monitor</h2>
{_html_table(normalized_error_rows, error_columns, "Run with --include-errors to add API and judge error monitoring.")}
</section>
</main>
</body>
</html>
'''
    report_path.write_text(html_text, encoding="utf-8")

def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    reward_counts = collections.Counter(str(r["reward"]) for r in records)
    raw_exit_counts = collections.Counter(r["exit_reason"] for r in records)
    exit_counts = collections.Counter(r["exit_category"] for r in records)
    exit_detail_counts = collections.Counter(r["exit_detail"] for r in records)
    retry_class_counts = collections.Counter(r["retry_class"] for r in records)
    cross: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for r in records:
        cross[r["exit_category"]][str(r["reward"])] += 1

    def rate(filter_fn) -> dict[str, Any]:
        subset = [r for r in records if filter_fn(r)]
        passed = sum(1 for r in subset if r["reward"] == 1.0)
        return {
            "passed": passed,
            "total": len(subset),
            "rate": None if not subset else passed / len(subset),
        }

    repo_rows = []
    by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_repo[r["repo"]].append(r)
    for repo, items in sorted(by_repo.items()):
        passed = sum(1 for r in items if r["reward"] == 1.0)
        repo_rows.append({"repo": repo, "passed": passed, "total": len(items), "rate": passed / len(items)})

    return {
        "total": len(records),
        "reward_counts": dict(reward_counts),
        "raw_exit_counts": dict(raw_exit_counts),
        "exit_counts": dict(exit_counts),
        "exit_detail_counts": dict(exit_detail_counts),
        "retry_class_counts": dict(retry_class_counts),
        "cross_exit_by_reward": {k: dict(v) for k, v in cross.items()},
        "filtered_rates": {
            "all": rate(lambda r: True),
            "exclude_llm_500": rate(lambda r: r["exit_category"] != "llm_500"),
            "exclude_llm_5xx": rate(lambda r: not is_llm_5xx(r["exit_category"])),
            "exclude_llm_errors": rate(lambda r: not is_llm_error(r["exit_category"])),
            "exit_none_only": rate(lambda r: r["exit_category"] == "none"),
        },
        "repo_rates": repo_rows,
    }


def examples_by_category(records: list[dict[str, Any]], max_per_category: int = 20) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        category = r["exit_category"]
        if category == "none" and r["reward"] == 1.0:
            continue
        bucket = out[category]
        if len(bucket) < max_per_category:
            bucket.append({
                "idx": r["traj_index"],
                "instance_id": r["instance_id"],
                "reward": r["reward"],
                "turns": r["turns"],
                "submitted": r["submitted"],
                "task_status": r.get("task_status"),
                "trajectory_count": r.get("trajectory_count"),
                "exit_reason": r["exit_reason"][:240],
                "exit_detail": r["exit_detail"],
                "retry_class": r["retry_class"],
            })
    return dict(out)


def pattern_diagnostics(records: list[dict[str, Any]], all_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    status_counts = collections.Counter(r.get("task_status", "unknown") for r in records)
    zero_turn_by_status = collections.Counter(
        r.get("task_status", "unknown") for r in records if r.get("turns") == 0
    )
    trajectory_counts = [r["trajectory_count"] for r in records if isinstance(r.get("trajectory_count"), int)]
    def slim(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "idx": r["traj_index"],
            "traj_id": r["traj_id"],
            "instance_id": r["instance_id"],
            "reward": r["reward"],
            "turns": r["turns"],
            "task_status": r.get("task_status"),
            "trajectory_count": r.get("trajectory_count"),
            "submitted": r["submitted"],
            "exit_category": r["exit_category"],
            "exit_detail": r["exit_detail"],
        }

    zero_turn_with_trajectory = [
        slim(r) for r in records
        if r.get("turns") == 0 and isinstance(r.get("trajectory_count"), int) and r["trajectory_count"] > 0
    ][:20]
    in_progress_with_reward = [
        slim(r) for r in records
        if r.get("task_status") == "in_progress" and r.get("reward") is not None
    ][:20]
    final_llm_errors = [slim(r) for r in records if r["exit_category"].startswith("llm_")][:20]
    reward_zero_no_exit = [
        slim(r) for r in records
        if r.get("reward") == 0.0 and r["exit_category"] == "none"
    ][:20]
    missing_or_tiny_trajectory = [
        slim(r) for r in records
        if r.get("trajectory_count") is None or (isinstance(r.get("trajectory_count"), int) and r["trajectory_count"] <= 2)
    ][:20]

    duplicate_conflicts = []
    by_instance: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in all_records.values():
        by_instance[rec["instance_id"]].append(rec)
    for instance_id, items in sorted(by_instance.items()):
        if len(items) <= 1:
            continue
        rewards = {r.get("reward") for r in items}
        exits = {r.get("exit_category") for r in items}
        statuses = {r.get("task_status") for r in items}
        if len(rewards) > 1 or len(exits) > 1 or len(statuses) > 1:
            duplicate_conflicts.append({
                "instance_id": instance_id,
                "count": len(items),
                "rewards": sorted(str(v) for v in rewards),
                "exit_categories": sorted(str(v) for v in exits),
                "task_statuses": sorted(str(v) for v in statuses),
                "traj_ids": [r["traj_id"] for r in sorted(items, key=lambda r: r["traj_id"])[:6]],
            })
            if len(duplicate_conflicts) >= 20:
                break

    trajectory_summary = None
    if trajectory_counts:
        trajectory_summary = {
            "count": len(trajectory_counts),
            "min": min(trajectory_counts),
            "max": max(trajectory_counts),
            "avg": sum(trajectory_counts) / len(trajectory_counts),
        }

    return {
        "task_status_counts": dict(status_counts),
        "zero_turn_by_status": dict(zero_turn_by_status),
        "trajectory_count_summary": trajectory_summary,
        "zero_turn_with_trajectory_examples": zero_turn_with_trajectory,
        "in_progress_with_reward_examples": in_progress_with_reward,
        "missing_or_tiny_trajectory_examples": missing_or_tiny_trajectory,
        "final_llm_error_examples": final_llm_errors,
        "reward_zero_no_exit_examples": reward_zero_no_exit,
        "duplicate_instance_conflicts": duplicate_conflicts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize Pangu-Coder / agentic RL training logs.")
    ap.add_argument("log_path", type=Path)
    ap.add_argument("--plot-pass-k", action="store_true", help="Deprecated compatibility flag; training pass-count summary is now the default.")
    ap.add_argument("--pass-k-max", type=int, default=8, help="Maximum pass-count bucket for train pass-count summaries.")
    ap.add_argument("--plot-output", type=Path, help="PNG or SVG path for the pass-count chart.")
    ap.add_argument("--pass-k-csv", type=Path, help="CSV path for train pass-count diagnostics.")
    ap.add_argument("--pass-k-mode", choices=("auto", "verl", "timely"), default="auto", help="Training step-boundary parser.")
    ap.add_argument("--include-errors", action="store_true", help="Add per-step API and judge error monitoring to the JSON output.")
    ap.add_argument("--report-html", type=Path, help="HTML path for a human-readable report with summary, chart, and tables.")
    args = ap.parse_args()

    rows = pass_k_distribution_rows(args.log_path, max_k=args.pass_k_max, mode=args.pass_k_mode)
    if not rows:
        raise SystemExit("No training pass-count rows found in log")

    if args.pass_k_csv:
        write_pass_k_csv(rows, args.pass_k_csv, args.pass_k_max)
    if args.plot_output:
        plot_pass_k_distribution(rows, args.plot_output, args.pass_k_max)

    payload = {
        "train_summary": True,
        "steps": len(rows),
        "step_min": min(row["step"] for row in rows),
        "step_max": max(row["step"] for row in rows),
        "csv": str(args.pass_k_csv) if args.pass_k_csv else None,
        "plot": str(args.plot_output) if args.plot_output else None,
        "report_html": str(args.report_html) if args.report_html else None,
        "rows": rows,
    }
    if args.include_errors:
        payload["error_monitor"] = analyze_error_monitor(args.log_path)
    if args.report_html:
        write_html_report(payload, args.report_html, args.pass_k_max)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
