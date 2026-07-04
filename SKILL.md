---
name: rl-log-analysis
description: Use when analyzing Pangu-Coder/agentic RL training logs, especially ModelArts Timely/OpenHands SDK runs, step1+ train batches, Reward statistics, timely/reward/mean, pass-count C=0..8 distributions, cross-epoch repeated dataset-instance comparisons, random complete-trajectory sampling, trajectory viewer API pulls, LLM API error codes, judge errors, Ray repeated-line expansion, retry/error pressure, reward=0/1 diagnostics, and MLflow run/experiment correlation when available.
---

# RL Log Analysis

Use this skill for Pangu-Coder / agentic RL **training** logs from ModelArts or local synced logs. Eval-step parsing is temporarily out of scope; do not assume `step0`, validation windows, padded eval batches, or canonical eval denominators unless the user explicitly restores that workflow.

## Core Rules

- Treat Timely/OpenHands SDK training logs as the default target. If the log has `process_message: coder_black_box_wrapper`, `Reward statistics` / `Reward 统计`, and `step:N - ... timely/reward/mean`, run the training pass-count summary first.
- When the user provides an MLflow experiment/run URL, run id, experiment id, ModelArts job id that maps to MLflow, or asks for monitoring context, combine the log analysis with the MLflow API access workflow. Keep the local log as the source of truth for per-trajectory reward/pass-counts, and use MLflow as the source of truth for run metadata, metric history, params/config, and artifact pointers.
- Training may start at `step:1`. A missing `step0` is normal for current runs and must not be reported as missing eval data.
- Do not insert eval semantics into pure training logs. `timely/reward/mean` is a logged training metric; it is not a validation metric unless the log name and user request prove otherwise.
- For repeated rollout training, group final rewards by `step` and `instance_id`, count how many rollouts for each instance have `reward=1`, and bucket instances as `C=0..8` unless a different rollout count is configured.
- In Timely/OpenHands SDK logs, distinguish two instance keys: use `Refining training data ... req_id=... sample_id=... done` only to group the 8 rollouts inside a step; for cross-epoch or training-effect comparisons, derive the stable dataset instance from `get log for <req_id> success: Starting native-tool OpenHands agent for <owner__repo-issue>` or `/output/status.json.instance_id`. Do not use transient `sample_id` as an epoch-stable key.
- When dataset size and train batch size imply epoch wraparound, verify repeats from the log using the stable dataset instance key before claiming second-epoch behavior. Compare repeated instances by `C_later - C_first`, reward sequences, and structured trajectory metrics such as turns, tool_calls, patch_size, model_query_time_sum, full_trajectory_len, and num_rounds.
- When comparing before/after trajectory patterns across epochs, do more than a coarse aggregate read. Randomly sample at least 5 complete repeated dataset-instance pairs with a fixed seed; "complete" means the earlier and later occurrences both have all 8 rollout session ids and every one of the 16 sessions has parsed structured trajectory metrics. For each sampled pair, inspect the full first-vs-later rollout set, include representative session ids, and write a side-by-side narrative covering pass@8/reward-sequence changes, turns/tool_calls, patch_size, model_query_time_sum, full_trajectory_len, num_rounds, submission/exit patterns, and any trajectory-viewer record errors.
- For sampled repeated instances that contain both pass and fail rollouts on the earlier and later epochs, add single-trajectory step-level comparisons: choose at least one `fail -> pass` pair and one `pass -> fail` pair when available, prefer trajectories with complete structured metrics and high information content. Do not stop at token/turn counts; inspect viewer `messages`, tool calls, and tool outputs to judge whether the agent located the relevant files, understood the issue, reproduced failure before editing, changed code, wrote or modified tests, ran tests after editing, and produced passing evidence. Include concise evidence snippets and caveat heuristic labels.
- For private-IP trajectory viewer APIs, bypass corporate environment proxies. In Python use `urllib.request.build_opener(urllib.request.ProxyHandler({}))`; with curl/PowerShell use an explicit no-proxy option. Treat HTTP 504 from a proxy as a transport artifact to debug before concluding the viewer service is unavailable.
- Use `reward_1` and `reward_mean` from parsed reward lines for per-step pass-count interpretation. Keep `metric_mean` only as the logged metric reference because it can be cumulative or smoothed.
- Reward must be counted from final reward logs, not inferred from `exit_reason`. Infrastructure errors and task failures can still have either `reward=0` or `reward=1`.
- Retry line counts are approximate when Ray emits repeated-line summaries or retry lines lack trajectory ids. Treat final trajectory outcome and reward lines as the reliable reward surface.
- When the user asks for err/error monitoring, pass `--include-errors`. It expands Ray `[repeated Nx across cluster]`, attributes events to `training/global_step:N`, counts rollout `LLM API error <code>` occurrences by HTTP code, and counts judge traceback/fallback/failure flow.
- Always inspect diagnostics beside aggregate statistics: `task_result_count`, `unique_instance_count`, `missing_reward_instance_count`, `incomplete_instance_count`, `overflow_instance_count`, `complete_step`, and whether the last step is partial.
- After counting, scan for suspicious patterns and representative examples: missing rewards, reward=0 with otherwise normal completion, repeated LLM API errors, trajectory retrieval failures, empty status files, or incomplete/tail batches.

## MLflow Companion Workflow

Use the MLflow API access skill/context when an MLflow URL or run context is available, especially the local context at:

```text
outputs\inspect-mlflow-api\SKILL.md
```

If that path is not present in the current workspace, ask the user for the absolute MLflow context path or use the known installed/context copy they provided.

For joint log + MLflow analysis:

1. Run the local log analyzer first with `--include-errors`, `--pass-k-csv`, `--plot-output`, and `--report-html`.
2. Parse the MLflow UI URL into `base_url` and `experiment_id`, then use read-only MLflow REST endpoints. For private IP hosts, retry proxy failures with `curl.exe --noproxy "*"`.
3. Search runs and identify the run by explicit `run_id`, job name, start time, or ModelArts/job metadata. Do not guess silently when multiple runs match.
4. Pull selected metric history rather than dumping full run payloads. Start with `timely/reward/mean`, `critic/rewards/mean`, pass-count or success-rate equivalents if present, loss/learning-rate/throughput metrics, and any logged error/abort/truncation counters.
5. Pull params/tags/config that affect interpretation: rollout count, batch size, max steps or trajectory timeout, dataset, model/checkpoint, reward manager, scaffold, and pass-k maximum.
6. Align axes explicitly. Compare log `step:N` / `training/global_step:N` with MLflow metric `step` and timestamp. State whether an MLflow metric appears point-in-time, cumulative, or smoothed.
7. Reconcile discrepancies: if log `reward_mean` differs from MLflow `timely/reward/mean`, explain likely causes such as smoothing, partial/tail step, different denominator, delayed logging, or missing reward lines.
8. If trajectory replay data is available, use MLflow metric timestamps as step boundaries for qualitative sampling, but do not replace the log-derived pass-count denominator with sampled trajectory rates.

If MLflow is inaccessible, authentication is missing, or the run cannot be identified safely, continue with log-only analysis and call out the missing MLflow evidence.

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

For cross-epoch trajectory-effect analysis, after producing the stable dataset-instance comparison table, run the complete-pair sampler:

```powershell
python scripts\sample_epoch_trajectory_pairs.py --comparison-csv analysis_outputs\epoch_dataset_instance_comparison.csv --metrics-csv analysis_outputs\trajectory_structured_metrics.csv --server http://<traj-viewer-host>:<port> --sample-size 5 --seed 20260704 --output-json analysis_outputs\sampled_epoch_trajectory_pairs.json --output-md analysis_outputs\sampled_epoch_trajectory_pairs.md --output-step-json analysis_outputs\sampled_step_level_trajectory_pairs.json --output-step-md analysis_outputs\sampled_step_level_trajectory_pairs.md --step-sample-numbers 4,5
```

This sampler should be part of the reported evidence whenever the user asks whether training is changing repeated instances across epochs. If the complete candidate count is below 5, state that limitation explicitly instead of silently falling back to a smaller qualitative sample.

## Output Fields

The script emits JSON with:

- `train_summary`: always `true` for the current CLI.
- `steps`, `step_min`, `step_max`: parsed training-step coverage. Current pure-training logs commonly start at `step_min=1`.
- `rows`: one row per step, including `reward_1`, `reward_mean`, `metric_mean`, `task_result_count`, `unique_instance_count`, `complete_step`, and buckets `C=0..C=8`.
- `error_monitor`: present with `--include-errors`; includes per-step `api_errors`, `judge_calls`, `judge_errors`, `judge_json_errors`, `judge_fallbacks`, `judge_failures`, `total_errors`, `start_time`, and optional trailing partial errors.
- `csv`, `plot`, and `report_html`: written artifact paths when requested. `report_html` is the easiest artifact to open first for human inspection.

For joint MLflow analysis, the chat/report summary should additionally include:

- MLflow source: base URL, experiment id, run id/name, and selected metric keys.
- Step alignment: log step range, MLflow metric step range, and any offset or missing steps.
- Metric comparison: log-derived `reward_1` / `reward_mean` / `C=0..C=8` versus MLflow reward or pass-rate metrics.
- Config context: rollout count, max steps/timeout, dataset/model/scaffold, and other params that explain denominators.
- Evidence gaps: inaccessible endpoints, ambiguous runs, missing metric histories, or metrics that are smoothed/cumulative.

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
