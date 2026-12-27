import io
import os
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vast_balance_guard as guard


class _FakeResponse(io.BytesIO):
    def __init__(self, payload: bytes, status: int = 200):
        super().__init__(payload)
        self.status = status


class BalanceGuardTests(unittest.TestCase):
    def emergency(self, upload_ok, fresh=True, stage="pretrain"):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                remote_base=tmp, ckpt_dir=tmp, proj_dir=tmp, folder_id="",
                guard_log=None, train_log=None, threshold=0.50, stage=stage,
                save_deadline=60, destroy_after_upload=True,
                instance_id="123", instance_api_key="test-key",
            )

            def signal_trainer(cmd):
                if cmd[:2] != ["pkill", "-INT"]:
                    return
                if stage == "pretrain":
                    for stem in ("ckpt_pretrain", "ckpt_optim"):
                        with (Path(tmp) / f"{stem}_final.safetensors").open("wb") as f:
                            f.truncate(101 * 1024 * 1024)
                    state = Path(tmp) / "train_state.txt"
                    state.write_text("step=42\ntokens_processed=688128\n")
                else:
                    for fname in (f"ckpt_{stage}_final.safetensors", f"ckpt_{stage}_optim.safetensors"):
                        with (Path(tmp) / fname).open("wb") as f:
                            f.truncate(101 * 1024 * 1024)
                    state = Path(tmp) / f"train_state_{stage}.txt"
                    state.write_text(f"step=42\nlast_ckpt=ckpt_{stage}_final.safetensors\n")
                if not fresh:
                    old = time.time() - 10
                    os.utime(state, (old, old))

            events = Mock()
            events.upload.return_value = upload_ok
            with (
                patch.object(guard, "log_msg"), patch.object(guard.time, "sleep"),
                patch.object(guard, "kill_uploads"),
                patch.object(guard.shutil, "which", return_value=None),
                patch.object(guard, "pgrep", side_effect=[False, True, False, False, False, False]),
                patch.object(guard, "run_cmd", side_effect=signal_trainer),
                patch.object(guard, "fast_zip_and_upload", events.upload),
                patch.object(guard, "destroy_instance", events.destroy),
            ):
                guard.trigger_emergency_save(args, 0.18)
            self.assertTrue((Path(tmp) / ".train_stop").is_file())
            self.assertTrue((Path(tmp) / guard.EMERGENCY_STOP_FILE).is_file())
            return events

    def test_destroys_only_after_upload(self):
        events = self.emergency(upload_ok=True)
        self.assertEqual([call[0] for call in events.mock_calls], ["upload", "destroy"])
        events.destroy.assert_called_once_with("test-key", "123")

    def test_destroys_sft_stage_without_tmux(self):
        events = self.emergency(upload_ok=True, stage="sft")
        self.assertEqual([call[0] for call in events.mock_calls], ["upload", "destroy"])

    def test_keeps_instance_when_upload_fails(self):
        events = self.emergency(upload_ok=False)
        events.upload.assert_called_once()
        events.destroy.assert_not_called()

    def test_keeps_instance_when_checkpoint_is_stale(self):
        events = self.emergency(upload_ok=True, fresh=False)
        events.upload.assert_not_called()
        events.destroy.assert_not_called()

    def test_destroy_request_targets_only_the_configured_contract(self):
        with patch.object(guard.urllib.request, "urlopen",
                          return_value=_FakeResponse(b'{"success":true}', 200)) as api:
            guard.destroy_instance("test-key", "123")
        request = api.call_args.args[0]
        self.assertEqual(request.get_method(), "DELETE")
        self.assertEqual(request.full_url, guard.VAST_INSTANCES_URL + "123/")
        self.assertIn("User-agent", request.headers)

    def test_destroy_accepts_204_and_404(self):
        with patch.object(guard.urllib.request, "urlopen", return_value=_FakeResponse(b"", 204)):
            guard.destroy_instance("test-key", "123")
        err404 = urllib.error.HTTPError("http://x", 404, "Not Found", {}, None)
        with patch.object(guard.urllib.request, "urlopen", side_effect=err404):
            guard.destroy_instance("test-key", "123")

    def test_fetch_credit_balance_fallback_and_nan_rejection(self):
        with patch.object(guard.urllib.request, "urlopen",
                          return_value=_FakeResponse(b'{"balance": 1.25}')):
            self.assertAlmostEqual(guard.fetch_credit("k"), 1.25)
        with patch.object(guard.urllib.request, "urlopen",
                          return_value=_FakeResponse(b'{"credit": "nan"}')):
            with self.assertRaises(ValueError):
                guard.fetch_credit("k")

    def test_promote_final_requires_complete_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "ckpt_pretrain_final.safetensors"
            with w.open("wb") as f:
                f.truncate(101 * 1024 * 1024)
            # Missing ckpt_optim_final.safetensors -> must NOT promote weights alone
            guard.promote_final_checkpoints(tmp, None, None)
            self.assertTrue(w.is_file())
            self.assertFalse((Path(tmp) / "ckpt_pretrain.safetensors").exists())

    def test_log_msg_handles_bare_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            prev = os.getcwd()
            try:
                os.chdir(tmp)
                guard.log_msg("hello", "guard.log")
                self.assertIn("hello", (Path(tmp) / "guard.log").read_text(encoding="utf-8"))
            finally:
                os.chdir(prev)


if __name__ == "__main__":
    unittest.main()
