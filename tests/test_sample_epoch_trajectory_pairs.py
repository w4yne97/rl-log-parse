import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "sample_epoch_trajectory_pairs.py"


def load_module():
    spec = importlib.util.spec_from_file_location("sample_epoch_trajectory_pairs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class SampleEpochTrajectoryPairsTest(unittest.TestCase):
    def test_samples_only_complete_pairs_and_writes_chinese_markdown(self):
        mod = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            comparison = tmpdir / "comparison.csv"
            metrics = tmpdir / "metrics.csv"
            out_json = tmpdir / "samples.json"
            out_md = tmpdir / "samples.md"

            comparison_rows = []
            metric_rows = []
            for idx in range(6):
                name = f"repo__issue-{idx}"
                first = [f"f{idx}_{i}" for i in range(8)]
                later = [f"l{idx}_{i}" for i in range(8)]
                comparison_rows.append(
                    {
                        "dataset_instance": name,
                        "first_step": "1",
                        "later_step": "8",
                        "C_first": str(idx % 4),
                        "C_later": str((idx % 4) + 1),
                        "delta_C": "1",
                        "seq_first": "10000000",
                        "seq_later": "11000000",
                        "first_sessions": "|".join(first),
                        "later_sessions": "|".join(later),
                    }
                )
                for side, sessions in (("first", first), ("later", later)):
                    for rollout_idx, sid in enumerate(sessions, start=1):
                        metric_rows.append(
                            {
                                "step": "1" if side == "first" else "8",
                                "dataset_instance": name,
                                "sample_id": f"sample-{idx}",
                                "session_id": sid,
                                "rollout_idx": str(rollout_idx),
                                "C": str(idx % 4),
                                "reward": "1" if rollout_idx <= (1 if side == "first" else 2) else "0",
                                "turns": str(10 + idx + rollout_idx + (5 if side == "later" else 0)),
                                "submitted": "True",
                                "patch_size": str(100 + idx),
                                "exit_reason": "",
                                "tool_calls": str(8 + rollout_idx),
                                "model_query_time_sum": str(20 + rollout_idx),
                                "model_query_time_avg": "2",
                                "env_execution_time_sum": "1",
                                "first_prompt_len": "1000",
                                "full_trajectory_len": str(2000 + rollout_idx),
                                "num_rounds": str(rollout_idx),
                                "initial_prompt": "",
                            }
                        )

            incomplete = {
                "dataset_instance": "repo__incomplete",
                "first_step": "1",
                "later_step": "8",
                "C_first": "0",
                "C_later": "0",
                "delta_C": "0",
                "seq_first": "00000000",
                "seq_later": "00000000",
                "first_sessions": "|".join(f"x{i}" for i in range(8)),
                "later_sessions": "|".join(f"y{i}" for i in range(7)),
            }
            comparison_rows.append(incomplete)

            write_csv(
                comparison,
                comparison_rows,
                [
                    "dataset_instance",
                    "first_step",
                    "later_step",
                    "C_first",
                    "C_later",
                    "delta_C",
                    "seq_first",
                    "seq_later",
                    "first_sessions",
                    "later_sessions",
                ],
            )
            write_csv(metrics, metric_rows, list(metric_rows[0].keys()))

            result = mod.run(
                comparison_csv=comparison,
                metrics_csv=metrics,
                viewer_csv=None,
                server=None,
                sample_size=5,
                seed=123,
                output_json=out_json,
                output_md=out_md,
                fields=mod.DEFAULT_VIEWER_FIELDS,
                limit=20000,
                timeout=1,
                retries=0,
                workers=2,
            )

            self.assertEqual(result["complete_candidate_count"], 6)
            self.assertEqual(result["sample_count"], 5)
            self.assertNotIn("repo__incomplete", {sample["dataset_instance"] for sample in result["samples"]})
            self.assertTrue(all(sample["first"]["rollout_count"] == 8 for sample in result["samples"]))
            self.assertTrue(all(sample["later"]["rollout_count"] == 8 for sample in result["samples"]))
            self.assertGreaterEqual(out_md.read_text(encoding="utf-8").count("## 样本"), 5)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["sample_count"], 5)

    def test_builds_step_level_flip_comparisons_for_selected_samples(self):
        mod = load_module()
        metrics_by_session = {}
        for side, rewards in (("first", [1, 1, 1, 0, 0, 0, 0, 0]), ("later", [0, 0, 0, 1, 1, 0, 0, 0])):
            for idx, reward in enumerate(rewards, start=1):
                sid = f"{side}-{idx}"
                metrics_by_session[sid] = {
                    "session_id": sid,
                    "rollout_idx": idx,
                    "reward": reward,
                    "turns": 10 + idx,
                    "tool_calls": 9 + idx,
                    "patch_size": 100 + idx,
                    "model_query_time_sum": 20 + idx,
                    "full_trajectory_len": 1000 + idx * 100,
                    "num_rounds": idx,
                    "submitted": "True",
                    "exit_reason": "",
                }
        sample = {
            "dataset_instance": "repo__issue-4",
            "first_step": 1,
            "later_step": 7,
            "first_sessions": [f"first-{i}" for i in range(1, 9)],
            "later_sessions": [f"later-{i}" for i in range(1, 9)],
        }
        viewer_by_session = {
            sid: {
                "session_id": sid,
                "viewer_ok": True,
                "records": [
                    {
                        "turn_index": turn,
                        "prompt_tokens": 100 * turn,
                        "completion_tokens": 10 * turn,
                        "total_tokens": 110 * turn,
                        "processing_duration_ms": 1000 * turn,
                        "error": "" if turn < 3 else None,
                    }
                    for turn in range(1, 4)
                ],
            }
            for sid in sample["first_sessions"] + sample["later_sessions"]
        }

        samples = [{**sample, "dataset_instance": f"repo__issue-{i}"} for i in range(1, 6)]
        comparisons = mod.build_step_level_comparisons(samples, metrics_by_session, viewer_by_session, sample_numbers=[4])

        self.assertEqual(len(comparisons), 2)
        labels = {item["transition"] for item in comparisons}
        self.assertEqual(labels, {"fail_to_pass", "pass_to_fail"})
        self.assertTrue(all(item["first"]["step_count"] == 3 for item in comparisons))
        self.assertTrue(all(item["later"]["step_count"] == 3 for item in comparisons))
        self.assertIn("逐步", comparisons[0]["notes"][0])

    def test_extracts_behavior_summary_from_tool_messages(self):
        mod = load_module()
        records = [
            {
                "messages": [
                    {"role": "assistant", "content": "I will inspect the response handling to understand the issue.", "tool_calls": [
                        {"id": "tc1", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "cd /testbed && rg -n 'code_has_body|app_iter' webob tests"})}}
                    ]},
                    {"role": "tool", "name": "terminal", "tool_call_id": "tc1", "content": "webob/response.py:323: elif app_iter is None or not code_has_body"},
                    {"role": "assistant", "content": "This looks like the problem: 204 responses replace app_iter without closing it.", "tool_calls": [
                        {"id": "tc2", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "cd /testbed && python -m pytest tests/test_response.py::test_204 -q"})}}
                    ]},
                    {"role": "tool", "name": "terminal", "tool_call_id": "tc2", "content": "FAILED tests/test_response.py::test_204"},
                    {"role": "assistant", "content": "I will patch response.py and add a regression test.", "tool_calls": [
                        {"id": "tc3", "type": "function", "function": {"name": "file_editor", "arguments": json.dumps({"command": "str_replace", "path": "/testbed/webob/response.py", "old_str": "app_iter = [b'']", "new_str": "if hasattr(app_iter, 'close'): app_iter.close()"})}},
                        {"id": "tc4", "type": "function", "function": {"name": "file_editor", "arguments": json.dumps({"command": "create", "path": "/testbed/tests/test_response_close.py", "file_text": "def test_close(): pass"})}}
                    ]},
                    {"role": "tool", "name": "file_editor", "tool_call_id": "tc3", "content": "The file /testbed/webob/response.py has been edited."},
                    {"role": "tool", "name": "file_editor", "tool_call_id": "tc4", "content": "File created at /testbed/tests/test_response_close.py."},
                    {"role": "assistant", "content": "Now I will run the targeted tests.", "tool_calls": [
                        {"id": "tc5", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "cd /testbed && python -m pytest tests/test_response_close.py tests/test_response.py::test_204 -q"})}}
                    ]},
                    {"role": "tool", "name": "terminal", "tool_call_id": "tc5", "content": "2 passed in 0.25s\n[Command finished with exit code 0]"},
                ]
            }
        ]

        events = mod.extract_behavior_events(records)
        summary = mod.summarize_behavior(events)

        self.assertTrue(summary["located_problem_file"])
        self.assertTrue(summary["understood_issue"])
        self.assertTrue(summary["reproduced_before_edit"])
        self.assertTrue(summary["edited_code"])
        self.assertTrue(summary["wrote_or_modified_tests"])
        self.assertTrue(summary["ran_tests_after_edit"])
        self.assertIn("webob/response.py", summary["edited_files"])
        self.assertIn("tests/test_response_close.py", summary["test_files_touched"])


if __name__ == "__main__":
    unittest.main()
