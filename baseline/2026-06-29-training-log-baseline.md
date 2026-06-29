# 2026-06-29 training-log baseline

Source log is not committed:

`D:\Chrome-downloads\modelarts-job-710acdf4-590d-4758-90ca-0071b14b07cc-worker-0 (4).txt`

Validation command:

```powershell
python rl-log-analysis-skill\scripts\analyze_rl_log.py "D:\Chrome-downloads\modelarts-job-710acdf4-590d-4758-90ca-0071b14b07cc-worker-0 (4).txt" --pass-k-mode auto --pass-k-csv "outputs\rl-log-analysis-skill-baseline\passk_train.csv" --plot-output "outputs\rl-log-analysis-skill-baseline\passk_train.svg" > "outputs\rl-log-analysis-skill-baseline\train_summary.json"
```

Key result:

- `train_summary=true`
- `step_min=1`
- `step_max=18`
- `steps=18`
- Each parsed step has `task_result_count=256`, `unique_instance_count=32`, and `max_rollouts_seen=8`.
