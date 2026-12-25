import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import vast_balance_guard as guard


class BalanceGuardTests(unittest.TestCase):
    def emergency(self, upload_ok, fresh=True):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                remote_base=tmp, ckpt_dir=tmp, proj_dir=tmp, folder_id="",
                guard_log=None, train_log=None, threshold=0.18,
                destroy_after_upload=True, instance_id="123", instance_api_key="test-key",
            )

            def signal_trainer(cmd):
                if cmd[:2] != ["pkill", "-INT"]:
                    return
                for stem in ("ckpt_pretrain", "ckpt_optim"):
                    with (Path(tmp) / f"{stem}_final.safetensors").open("wb") as f:
                        f.truncate(101 * 1024 * 1024)
                state = Path(tmp) / "train_state.txt"
                state.write_text("step=42\ntokens_processed=688128\n")
                if not fresh:
                    old = time.time() - 10
                    os.utime(state, (old, old))

            events = Mock()
            events.upload.return_value = upload_ok
            with (
                patch.object(guard, "log_msg"), patch.object(guard.time, "sleep"),
                patch.object(guard, "kill_uploads"),
                patch.object(guard, "pgrep", side_effect=[False, True, False, False, False, False]),
                patch.object(guard, "run_cmd", side_effect=signal_trainer),
                patch.object(guard, "fast_zip_and_upload", events.upload),
                patch.object(guard, "destroy_instance", events.destroy),
            ):
                guard.trigger_emergency_save(args, 0.18)
            self.assertTrue((Path(tmp) / ".train_stop").is_file())
            return events

    def test_destroys_only_after_upload(self):
        events = self.emergency(upload_ok=True)
        self.assertEqual([call[0] for call in events.mock_calls], ["upload", "destroy"])
        events.destroy.assert_called_once_with("test-key", "123")

    def test_keeps_instance_when_upload_fails(self):
        events = self.emergency(upload_ok=False)
        events.upload.assert_called_once()
        events.destroy.assert_not_called()

    def test_keeps_instance_when_checkpoint_is_stale(self):
        events = self.emergency(upload_ok=True, fresh=False)
        events.upload.assert_not_called()
        events.destroy.assert_not_called()

    def test_destroy_request_targets_only_the_configured_contract(self):
        with patch.object(guard.urllib.request, "urlopen", return_value=io.BytesIO(b'{"success":true}')) as api:
            guard.destroy_instance("test-key", "123")
        request = api.call_args.args[0]
        self.assertEqual(request.get_method(), "DELETE")
        self.assertEqual(request.full_url, guard.VAST_INSTANCES_URL + "123/")


if __name__ == "__main__":
    unittest.main()
