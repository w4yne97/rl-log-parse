import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import scripts.analyze_traj_viewer_from_log as analyze_viewer
import scripts.summarize_trajectory_viewer as summarize_viewer


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps({"ok": True}).encode("utf-8")


def _assert_get_json_uses_no_proxy(module):
    calls = []

    class _Opener:
        def open(self, url, timeout):
            calls.append(("open", url, timeout))
            return _Response()

    def fake_proxy_handler(proxies):
        calls.append(("proxy_handler", proxies))
        return ("proxy_handler", proxies)

    def fake_build_opener(*handlers):
        calls.append(("build_opener", handlers))
        return _Opener()

    def fail_urlopen(*_args, **_kwargs):
        raise AssertionError("get_json should bypass urllib.request.urlopen environment proxies")

    with (
        mock.patch.object(module.urllib.request, "ProxyHandler", fake_proxy_handler),
        mock.patch.object(module.urllib.request, "build_opener", fake_build_opener),
        mock.patch.object(module.urllib.request, "urlopen", fail_urlopen),
    ):
        assert module.get_json("http://7.242.107.131:12300/health", timeout=1) == {"ok": True}
    assert ("proxy_handler", {}) in calls
    assert any(call[0] == "build_opener" for call in calls)
    assert any(call[0] == "open" for call in calls)


class TrajectoryViewerProxyTests(unittest.TestCase):
    def test_analyze_viewer_get_json_bypasses_environment_proxy(self):
        _assert_get_json_uses_no_proxy(analyze_viewer)

    def test_summarize_viewer_get_json_bypasses_environment_proxy(self):
        _assert_get_json_uses_no_proxy(summarize_viewer)


if __name__ == "__main__":
    unittest.main()
