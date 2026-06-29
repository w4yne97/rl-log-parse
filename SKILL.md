---
name: rl-log-analysis
description: Use when analyzing Pangu-Coder/agentic RL training logs, especially ModelArts Timely/OpenHands SDK runs, step1+ train batches, Reward statistics, timely/reward/mean, pass-count C=0..8 distributions, LLM API error codes, judge errors, Ray repeated-line expansion, retry/error pressure, trajectory retrieval issues, and reward=0/1 diagnostics.
---

# RL Log Analysis

Use this skill for Pangu-Coder / agentic RL **training** logs from ModelArts or local synced logs. Eval-step parsing is temporarily out of scope; do not assume `step0`, validation windows, padded eval batches, or canonical eval denominators unless the user explicitly restores that workflow.

## Core Rules

- Treat Timely/OpenHands SDK training logs as the default target. If the log has `process_message: coder_black_box_wrapper`, `Reward statistics` / `Reward 统计`, and `step:N - ... timely/reward/mean`, run the training pass-count summary first.
- Training may start at `step:1`. A missing `step0` is normal for current runs and must not be reported as missing eval data.
- Do not insert eval semantics into pure training logs. `timely/reward/mean` is a logged training metric; it is not a validation metric unless the log name and user request prove otherwise.
- For repeated rollout training, group final rewards by `step` and `instance_id`, count how many rollouts for each instance have `reward=1`, and bucket instances as `C=0..8` unless a different rollout count is configured.
- Use `reward_1` and `reward_mean` from parsed reward lines for per-step pass-count interpretation. Keep `metric_mean` only as the logged metric reference because it can be cumulative or smoothed.
- Reward must be counted from final reward logs, not inferred from `exit_reason`. Infrastructure errors and task failures can still have either `reward=0` or `reward=1`.
- Retry line counts are approximate when Ray emits repeated-line summaries or retry lines lack trajectory ids. Treat final trajectory outcome and reward lines as the reliable reward surface.
- When the user asks for err/error monitoring, pass `--include-errors`. It expands Ray `[repeated Nx across cluster]`, attributes events to `training/global_step:N`, counts rollout `LLM API error <code>` occurrences by HTTP code, and counts judge traceback/fallback/failure flow.
- Always inspect diagnostics beside aggregate statistics: `task_result_count`, `unique_instance_count`, `missing_reward_instance_count`, `incomplete_instance_count`, `overflow_instance_count`, `complete_step`, and whether the last step is partial.
- After counting, scan for suspicious patterns and representative examples: missing rewards, reward=0 with otherwise normal completion, repeated LLM API errors, trajectory retrieval failures, empty status files, or incomplete/tail batches.

## Recommended Script

Use `scripts/analyze_rl_log.py`. The CLI defaults to training summary mode.

```powershell
python C:\Users\w00932565\.codex\skills\rl-log-analysis\scripts\analyze_rl_log.py "D:\Chrome-downloads\modelarts-job.log" --pass-k-mode auto --include-errors --pass-k-csv "analysis_outputs\passk.csv" --plot-output "analysis_outputs\passk.svg" --report-html "analysis_outputs\report.html"
```

Notes:

- Prefer `.svg` for `--plot-output` in lightweight Python environments. Use `.png` only when `matplotlib` is installed.
- Use `--report-html` for the main human-readable report; it includes summary cards, pass-count tables, error-monitor tables, and embeds the SVG chart when available.
- `--plot-pass-k` is kept as a compatibility flag, but pass-count training summary is already the default.
- Use `--pass-k-mode timely` when you know the log is Timely/OpenHands SDK and has no `generate_sequences` markers.
- Use `--pass-k-max <n>` if the rollout count is not 8.
- Use `--include-errors` for per-step LLM API and judge error monitoring.

## Output Fields

The script emits JSON with:

- `train_summary`: always `true` for the current CLI.
- `steps`, `step_min`, `step_max`: parsed training-step coverage. Current pure-training logs commonly start at `step_min=1`.
- `rows`: one row per step, including `reward_1`, `reward_mean`, `metric_mean`, `task_result_count`, `unique_instance_count`, `complete_step`, and buckets `C=0..C=8`.
- `error_monitor`: present with `--include-errors`; includes per-step `api_errors`, `judge_calls`, `judge_errors`, `judge_json_errors`, `judge_fallbacks`, `judge_failures`, `total_errors`, `start_time`, and optional trailing partial errors.
- `csv`, `plot`, and `report_html`: written artifact paths when requested. `report_html` is the easiest artifact to open first for human inspection.

## Error Monitoring Semantics

`error_monitor` follows the per-step error table script's accounting:

- Step attribution: events since the previous `training/global_step` boundary are attributed to the completed step `N`.
- API counts: `api_errors` counts occurrences of `LLM API error <code>`, not unique affected trajectories.
- Ray repeats: `[repeated Nx across cluster]` multiplies counts by `N`.
- Judge flow: `judge_errors` counts `[judge] Error: Traceback`; `judge_json_errors` is the JSONDecodeError subset; `judge_fallbacks` counts `Fall back to yibuapi`; `judge_failures` counts `[judge] Result` with `judge_succeed': False`.
- Tail errors: events after the last completed step are reported under `error_monitor.tail` with `partial=true`.

## Useful Log Patterns

- Timely step metric: `step:<n> - ... timely/reward/mean:<value>`
- Error step boundary: `training/global_step:<n>`
- Timely batch marker: `process_message: coder_black_box_wrapper batch_id <b> iter <i> stamp [...]`
- Trajectory metadata: `trajectory_id='...' instance_id='...'`
- Reward result: `Reward 统计: ... R=1.0...['(<traj_id>,passed/total)'] ... R=0.0...['(<traj_id>,passed/total)']`
- Retry/API error: `[retry <k>/<limit>] LLM API error <code>` or `LLM API error <code>`
- Judge error: `[judge] Error: Traceback`
- Judge fallback/failure: `Fall back to yibuapi`, `[judge] Result ... judge_succeed': False`
- Successful LLM marker: `[tokens] prompt=<n>, completion=<n>, cost=<n>, response_id=<id>`
- API access log: `POST /v1/completions ... <status_code>`
- Trajectory retrieval: `Get trajectory success, session_id: <traj_id>, count: <n>`
- Trajectory retrieval retry: `Retry <k>/<limit> for session_id: <traj_id> due to error: ...`
- Missing status file: `split: cannot open '/output/status.json' for reading`

## Common Mistakes

- Do not run `--step 0 --expected-unique 100` on current pure-training logs.
- Do not call `timely/reward/mean` a validation metric in logs that have no eval phase.
- Do not treat a low or absent `metric_mean` as the source of truth when reward lines provide per-step `reward_1` and `reward_mean`.
- Do not hide partial or incomplete steps; label them with the CSV diagnostics and `error_monitor.tail`.
- Do not count retry lines as failed trajectories without checking final reward and final status.
- Do not interpret `error_monitor.api_errors` as unique affected trajectories. It counts log occurrences with Ray repeated-line expansion.
