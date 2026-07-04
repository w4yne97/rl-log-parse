import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_rl_log.py"


class TrainSummaryCliTest(unittest.TestCase):
    def test_default_cli_summarizes_step1_timely_training_log(self):
        tmp_dir = ROOT / "work-test-output" / self._testMethodName
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_path = tmp_dir / "timely-step1.log"
        log_path.write_text(
            "\n".join(
                [
                    "2026-06-28|INFO|runner|trajectory_id='traj-1a' instance_id='owner__repo-1'",
                    "2026-06-28|INFO|reward|Reward 统计: dataset=swerebench, scaffold=openhands_sdk, R=1.0(ok)=1['(traj-1a,1/1)'], R=0.0(fail)=0[]",
                    "2026-06-28|INFO|runner|trajectory_id='traj-1b' instance_id='owner__repo-1'",
                    "2026-06-28|INFO|reward|Reward 统计: dataset=swerebench, scaffold=openhands_sdk, R=1.0(ok)=0[], R=0.0(fail)=1['(traj-1b,0/1)']",
                    "2026-06-28|INFO|metrics|step:1 - train/timely/reward/mean:0.5",
                ]
            ),
            encoding="utf-8",
        )

        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(log_path)],
            check=True,
            capture_output=True,
            text=True,
        )

        payload = json.loads(result.stdout)
        self.assertIs(payload["train_summary"], True)
        self.assertEqual(payload["step_min"], 1)
        self.assertEqual(payload["step_max"], 1)
        self.assertEqual(payload["rows"][0]["reward_1"], 1)
        self.assertEqual(payload["rows"][0]["reward_mean"], 0.5)
        self.assertEqual(payload["rows"][0]["C=1"], 1)

    def test_include_errors_adds_step_error_monitoring(self):
        tmp_dir = ROOT / "work-test-output" / self._testMethodName
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_path = tmp_dir / "timely-step1-errors.log"
        log_path.write_text(
            "\n".join(
                [
                    "2026-06-28 10:00:00,000|INFO|runner|trajectory_id='traj-1a' instance_id='owner__repo-1'",
                    "2026-06-28 10:00:01,000|ERROR|agent|[retry 1/3] LLM API error 500",
                    "2026-06-28 10:00:02,000|ERROR|agent|[repeated 3x across cluster] LLM API error 502",
                    "2026-06-28 10:00:03,000|ERROR|judge|[judge] Error: Traceback",
                    "2026-06-28 10:00:04,000|INFO|judge|Fall back to yibuapi",
                    "2026-06-28 10:00:05,000|INFO|judge|[judge] Result {'judge_succeed': False}",
                    "2026-06-28 10:00:06,000|INFO|reward|Reward 统计: dataset=swerebench, scaffold=openhands_sdk, R=1.0(ok)=1['(traj-1a,1/1)'], R=0.0(fail)=0[]",
                    "2026-06-28 10:00:07,000|INFO|metrics|step:1 - train/timely/reward/mean:1.0 training/global_step:1",
                ]
            ),
            encoding="utf-8",
        )

        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(log_path), "--include-errors"],
            check=True,
            capture_output=True,
            text=True,
        )

        payload = json.loads(result.stdout)
        monitor = payload["error_monitor"]
        self.assertEqual(monitor["api_codes"], ["500", "502"])
        self.assertEqual(monitor["step_min"], 1)
        self.assertEqual(monitor["step_max"], 1)
        row = monitor["rows"][0]
        self.assertEqual(row["step"], 1)
        self.assertEqual(row["reward_mean"], 1.0)
        self.assertEqual(row["api_errors"], {"500": 1, "502": 3})
        self.assertEqual(row["judge_errors"], 1)
        self.assertEqual(row["judge_fallbacks"], 1)
        self.assertEqual(row["judge_failures"], 1)
        self.assertEqual(row["judge_calls"], 1)
        self.assertEqual(row["total_errors"], 7)

    def test_timely_training_log_groups_req_id_rewards_by_sample_id(self):
        tmp_dir = ROOT / "work-test-output" / self._testMethodName
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_path = tmp_dir / "timely-step1-sample-id.log"
        log_path.write_text(
            "\n".join(
                [
                    "2026-06-28|INFO|reward|Reward 统计: dataset=swerebench, scaffold=openhands_sdk, R=1.0(ok)=1['(req-a,1/1)'], R=0.0(fail)=0[]",
                    "2026-06-28|INFO|trainer|Refining training data of 'coder_black_box_wrapper' req_id='req-a' sample_id='sample-1' done.",
                    "2026-06-28|INFO|reward|Reward 统计: dataset=swerebench, scaffold=openhands_sdk, R=1.0(ok)=0[], R=0.0(fail)=1['(req-b,0/1)']",
                    "2026-06-28|INFO|trainer|Refining training data of 'coder_black_box_wrapper' req_id='req-b' sample_id='sample-1' done.",
                    "2026-06-28|INFO|metrics|step:1 - train/timely/reward/mean:0.5",
                ]
            ),
            encoding="utf-8",
        )

        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(log_path), "--pass-k-max", "2"],
            check=True,
            capture_output=True,
            text=True,
        )

        payload = json.loads(result.stdout)
        row = payload["rows"][0]
        self.assertEqual(row["unique_instance_count"], 1)
        self.assertEqual(row["max_rollouts_seen"], 2)
        self.assertEqual(row["C=1"], 1)
    def test_report_html_writes_human_readable_tables(self):
        tmp_dir = ROOT / "work-test-output" / self._testMethodName
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_path = tmp_dir / "timely-step1-errors.log"
        report_path = tmp_dir / "report.html"
        log_path.write_text(
            "\n".join(
                [
                    "2026-06-28 10:00:00,000|INFO|runner|trajectory_id='traj-1a' instance_id='owner__repo-1'",
                    "2026-06-28 10:00:01,000|ERROR|agent|[retry 1/3] LLM API error 500",
                    "2026-06-28 10:00:02,000|ERROR|agent|[repeated 2x across cluster] LLM API error 502",
                    "2026-06-28 10:00:03,000|ERROR|judge|[judge] Error: Traceback",
                    "2026-06-28 10:00:04,000|INFO|reward|Reward 统计: dataset=swerebench, scaffold=openhands_sdk, R=1.0(ok)=1['(traj-1a,1/1)'], R=0.0(fail)=0[]",
                    "2026-06-28 10:00:05,000|INFO|metrics|step:1 - train/timely/reward/mean:1.0 training/global_step:1",
                ]
            ),
            encoding="utf-8",
        )

        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(log_path),
                "--include-errors",
                "--report-html",
                str(report_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        payload = json.loads(result.stdout)
        self.assertEqual(payload["report_html"], str(report_path))
        html = report_path.read_text(encoding="utf-8")
        self.assertIn("<title>RL Log Analysis Report</title>", html)
        self.assertIn("Training Summary", html)
        self.assertIn("Pass-Count Distribution", html)
        self.assertIn("Per-Step Error Monitor", html)
        self.assertIn("<td>1</td>", html)
        self.assertIn("<td>1.000</td>", html)
        self.assertIn("api_500", html)
        self.assertIn("api_502", html)

if __name__ == "__main__":
    unittest.main()
