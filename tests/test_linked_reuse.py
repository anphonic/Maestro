"""Linked-folder reuse: only byte-verified files replace a Hub download."""
import ast
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from shared.utils.linked_reuse import reuse_verified_linked_file  # noqa: E402

PAYLOAD = b"published h3 audio vae bytes"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


class LinkedReuseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.primary = base / "maestro" / "ckpts"
        self.comfy = base / "ComfyUI" / "models"
        (self.comfy / "vae").mkdir(parents=True)
        self.primary.mkdir(parents=True)
        self.roots = [str(self.primary), str(self.comfy / "vae"), "."]
        self.destination = self.primary / "minimax_h3" / "vae" / "audio.safetensors"
        self.metadata = Mock(return_value=(len(PAYLOAD), DIGEST))
        threshold = patch("shared.utils.linked_reuse.MIN_REUSE_BYTES", 0)
        threshold.start()
        self.addCleanup(threshold.stop)

    def reuse(self, roots=None):
        return reuse_verified_linked_file(
            "Comfy-Org/MiniMax-H3", "rev", "vae/audio.safetensors",
            str(self.destination), roots or self.roots, metadata=self.metadata,
        )

    def test_identical_file_in_linked_category_folder_is_linked(self):
        source = self.comfy / "vae" / "audio.safetensors"
        source.write_bytes(PAYLOAD)
        self.assertEqual(self.reuse(), str(source))
        self.assertEqual(self.destination.read_bytes(), PAYLOAD)
        self.assertEqual(source.read_bytes(), PAYLOAD)  # linked root untouched
        self.metadata.assert_called_once_with("Comfy-Org/MiniMax-H3", "rev", "vae/audio.safetensors")

    def test_linked_models_root_uses_hub_source_folder_layout(self):
        source = self.comfy / "vae" / "audio.safetensors"
        source.write_bytes(PAYLOAD)
        self.assertEqual(self.reuse([str(self.primary), str(self.comfy)]), str(source))

    def test_same_name_with_different_bytes_is_not_reused(self):
        (self.comfy / "vae" / "audio.safetensors").write_bytes(b"x" * len(PAYLOAD))
        self.assertIsNone(self.reuse())
        self.assertFalse(os.path.lexists(self.destination))

    def test_size_mismatch_skips_hashing_and_reuse(self):
        (self.comfy / "vae" / "audio.safetensors").write_bytes(PAYLOAD + b"!")
        self.assertIsNone(self.reuse())
        self.assertFalse(os.path.lexists(self.destination))

    def test_no_candidate_makes_no_metadata_request(self):
        self.assertIsNone(self.reuse())
        self.metadata.assert_not_called()

    def test_small_files_are_downloaded_without_a_hub_request(self):
        (self.comfy / "vae" / "audio.safetensors").write_bytes(PAYLOAD)
        with patch("shared.utils.linked_reuse.MIN_REUSE_BYTES", len(PAYLOAD) + 1):
            self.assertIsNone(self.reuse())
        self.metadata.assert_not_called()

    def test_primary_root_is_never_a_source(self):
        (self.primary / "audio.safetensors").write_bytes(PAYLOAD)
        self.assertIsNone(self.reuse([str(self.primary)]))
        self.metadata.assert_not_called()

    def test_unverifiable_or_offline_falls_back_to_download(self):
        (self.comfy / "vae" / "audio.safetensors").write_bytes(PAYLOAD)
        self.metadata.return_value = None
        self.assertIsNone(self.reuse())
        self.metadata.side_effect = OSError("offline")
        self.assertIsNone(self.reuse())
        self.assertFalse(os.path.lexists(self.destination))

    def test_existing_destination_is_never_replaced(self):
        (self.comfy / "vae" / "audio.safetensors").write_bytes(PAYLOAD)
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(b"existing")
        self.assertIsNone(self.reuse())
        self.assertEqual(self.destination.read_bytes(), b"existing")

    def test_dangling_link_is_removed_and_never_written_through(self):
        gone = self.comfy / "vae" / "moved-away.safetensors"
        self.destination.parent.mkdir(parents=True)
        try:
            os.symlink(gone, self.destination)
        except (OSError, NotImplementedError):
            self.skipTest("File symlinks are unavailable in this environment")
        self.assertIsNone(self.reuse())
        self.assertFalse(os.path.lexists(self.destination))
        self.assertFalse(gone.exists())
        source = self.comfy / "vae" / "audio.safetensors"
        source.write_bytes(PAYLOAD)
        os.symlink(gone, self.destination)
        self.assertEqual(self.reuse(), str(source))
        self.assertEqual(os.path.realpath(self.destination), os.path.realpath(source))


class ProcessFilesDefReuseTests(unittest.TestCase):
    """The real wgp.process_files_def skips the download after a reuse."""

    @classmethod
    def setUpClass(cls):
        tree = ast.parse((ROOT / "app/wgp.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "process_files_def")
        cls.code = compile(ast.Module(body=[function], type_ignores=[]), "wgp.py", "exec")

    def test_h3_vae_manifest_links_verified_comfy_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            primary, comfy_vae = base / "ckpts", base / "ComfyUI" / "models" / "vae"
            primary.mkdir()
            comfy_vae.mkdir(parents=True)
            (comfy_vae / "minimax_h3_audio_vae_fp32.safetensors").write_bytes(PAYLOAD)
            roots = [str(primary), str(comfy_vae)]
            download = Mock()
            namespace = {"os": os, "hf_download_with_public_fallback": download,
                         "fl": SimpleNamespace(get_smart_download_root=lambda _: str(primary),
                                               get_checkpoints_paths=lambda: roots)}
            exec(self.code, namespace)
            with patch("shared.utils.linked_reuse.hub_lfs_metadata",
                       return_value=(len(PAYLOAD), DIGEST)), \
                    patch("shared.utils.linked_reuse.MIN_REUSE_BYTES", 0):
                namespace["process_files_def"](
                    repoId="Comfy-Org/MiniMax-H3", revision="rev", sourceFolderList=["vae"],
                    targetFolderList=["minimax_h3"], fileList=[["minimax_h3_audio_vae_fp32.safetensors"]])
            download.assert_not_called()
            linked = primary / "minimax_h3" / "vae" / "minimax_h3_audio_vae_fp32.safetensors"
            self.assertEqual(linked.read_bytes(), PAYLOAD)


if __name__ == "__main__":
    unittest.main()
