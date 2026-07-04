# rl-log-analysis

Codex skill and helper CLI for analyzing Pangu-Coder / agentic RL training logs, with optional MLflow run correlation.

This repository is a complete Codex skill folder: it contains `SKILL.md`,
`agents/openai.yaml`, and the reusable analyzer script under `scripts/`.
Install the repository as a folder named `rl-log-analysis` inside your Codex
skills directory so another Codex/LLM session can discover and use it.

## Install

### Windows PowerShell

```powershell
$skillDir = "$env:USERPROFILE\.codex\skills\rl-log-analysis"
git clone https://github.com/w4yne97/rl-log-parse.git $skillDir
python "$skillDir\scripts\analyze_rl_log.py" --help
```

### macOS / Linux

```bash
skill_dir="${CODEX_HOME:-$HOME/.codex}/skills/rl-log-analysis"
git clone https://github.com/w4yne97/rl-log-parse.git "$skill_dir"
python "$skill_dir/scripts/analyze_rl_log.py" --help
```

If the skill already exists, update it with:

```bash
cd path/to/rl-log-analysis
git pull
```

## What The Skill Does

Use this skill for ModelArts Timely/OpenHands SDK training logs that contain:

- `process_message: coder_black_box_wrapper`
- `Reward statistics` or `Reward 统计`
- `step:N - ... timely/reward/mean`
- optional `training/global_step:N`, `LLM API error <code>`, and judge logs

The current workflow is training-first. It summarizes repeated rollout pass
counts by step and instance. When an MLflow experiment/run URL or run id is
available, use MLflow as companion evidence for metric history, run params,
tags, and artifacts while keeping the worker log as the source of truth for
per-trajectory rewards. Eval-step parsing is intentionally out of scope unless
the skill instructions are updated later.

## Optional MLflow Companion Analysis

This skill can be paired with an MLflow API access context when the user provides an MLflow URL, experiment id, run id, or ModelArts job context. The common local context path is:

```text
outputs\inspect-mlflow-api\SKILL.md
```

If that context is available, read it after `SKILL.md` and use read-only MLflow REST calls to fetch selected run metadata, params, tags, artifact pointers, and metric history. For internal IP hosts, retry proxy 504s with `curl.exe --noproxy "*"`.

Recommended joint workflow:

1. Generate the log report with `--include-errors`, `--pass-k-csv`, `--plot-output`, and `--report-html`.
2. Identify the matching MLflow run from explicit run id, run name, job metadata, start time, or experiment search results.
3. Pull only the metric histories needed for comparison, such as `timely/reward/mean`, `critic/rewards/mean`, pass-rate equivalents, loss/learning-rate/throughput, and error/abort/truncation counters.
4. Align log steps with MLflow metric steps and timestamps; state offsets, missing steps, and whether a metric appears smoothed or cumulative.
5. Summarize discrepancies between log-derived `reward_mean` / `C=0..C=8` and MLflow metrics, plus config context such as rollout count, max steps, dataset, model, and scaffold.

If MLflow is unavailable or the matching run is ambiguous, produce the log-only report and call out the evidence gap.

## CLI Usage

Basic JSON summary:

```powershell
python scripts\analyze_rl_log.py "D:\Chrome-downloads\modelarts-job.log"
```

Recommended human-readable report:

```powershell
python scripts\analyze_rl_log.py "D:\Chrome-downloads\modelarts-job.log" `
  --pass-k-mode auto `
  --include-errors `
  --pass-k-csv "analysis_outputs\passk.csv" `
  --plot-output "analysis_outputs\passk.svg" `
  --report-html "analysis_outputs\report.html"
```

The same command on macOS/Linux:

```bash
python scripts/analyze_rl_log.py "/path/to/modelarts-job.log" \
  --pass-k-mode auto \
  --include-errors \
  --pass-k-csv "analysis_outputs/passk.csv" \
  --plot-output "analysis_outputs/passk.svg" \
  --report-html "analysis_outputs/report.html"
```

## Inputs

The required input is one log file path:

```text
log_path
```

Useful options:

- `--pass-k-mode auto|timely|verl`: select the training step-boundary parser.
- `--pass-k-max 8`: set the maximum pass-count bucket, defaulting to `C=0..C=8`.
- `--include-errors`: add per-step LLM API and judge error monitoring.
- `--pass-k-csv <path>`: write pass-count diagnostics as CSV.
- `--plot-output <path>`: write pass-count chart as SVG or PNG.
- `--report-html <path>`: write a browser-friendly HTML report.

Use `.svg` for `--plot-output` in lightweight Python environments. PNG output
uses `matplotlib` when it is installed.

## Outputs

The script always prints JSON to stdout. Important fields include:

- `train_summary`: always `true` for the current CLI.
- `steps`, `step_min`, `step_max`: parsed training-step coverage.
- `rows`: one row per step, including `reward_1`, `reward_mean`,
  `metric_mean`, `task_result_count`, `unique_instance_count`,
  `complete_step`, and buckets `C=0..C=8`.
- `error_monitor`: present when `--include-errors` is used.
- `csv`, `plot`, `report_html`: artifact paths when requested.

The HTML report is the best artifact to open first. It includes summary cards,
an embedded SVG chart when available, a pass-count table, and a per-step error
table.

## Verify

Run the unit tests from the repository root:

```powershell
python -m unittest discover -s tests
```

Expected result:

```text
Ran 3 tests
OK
```

## Notes For LLM Agents

When using this repository as a Codex skill:

1. Read `SKILL.md` first after the skill triggers.
2. Prefer running `scripts/analyze_rl_log.py` instead of reimplementing parsing.
3. For human review, request `--report-html`, `--pass-k-csv`, and
   `--plot-output` together.
4. If an MLflow URL/run is available, read the MLflow API context and compare
   selected metric histories against the log-derived report.
5. Do not treat `timely/reward/mean` as eval accuracy unless the log proves an
   eval phase.
6. Do not infer reward from `exit_reason`; use final reward lines.
7. Label partial or incomplete steps using the diagnostics in `rows`.
