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


if __name__ == "__main__":
    unittest.main()
