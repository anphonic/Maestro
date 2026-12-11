"""Reuse byte-identical model files from linked folders instead of downloading.

Linked model folders (Settings → model folders, or ComfyUI → link) are
searched for reads, but only under Maestro's own relative layout, e.g.
``minimax_h3/vae/<file>``. ComfyUI and other apps keep the same published
file under their own layout (``models/vae/<file>``), so Maestro used to
download a second copy of a file the user already had.

Before a Hub download, this module looks for a file with the same name in
the linked (external) roots. It is reused only when its size and SHA-256
equal the Hub's own LFS metadata for the exact repo, revision and path being
downloaded. A filename alone is never accepted. A verified file is linked
into Maestro's writable download target (symlink, else hardlink), so the
linked installation is never modified and every existing lookup keeps
working unchanged. Any failure (offline, no LFS digest, no match, links not
permitted) returns ``None`` and the caller downloads as before.
"""
from __future__ import annotations

import hashlib
import os
from typing import Callable, Iterable, Optional, Sequence

from shared.utils.files_locator import is_external_root

_HASH_CHUNK_BYTES = 8 * 1024 * 1024
# Small files (configs, tokenizers) download in moments; verifying a linked
# copy would cost a Hub request and a hash for no real saving.
MIN_REUSE_BYTES = 16 * 1024 * 1024


def _candidate_paths(roots: Sequence[str], names: Iterable[str], source_folder: str) -> list[str]:
    """Same-named regular files directly in, or in the source-folder
    subdirectory of, each external linked root. Index 0 (the download
    target) is skipped: it is Maestro's own folder."""
    found, seen = [], set()
    for root in list(roots)[1:]:
        if not isinstance(root, str) or not is_external_root(root):
            continue
        for name in names:
            relatives = [name]
            if source_folder:
                relatives.append(os.path.join(source_folder, name))
            for relative in relatives:
                path = os.path.join(root, relative)
                key = os.path.normcase(os.path.realpath(path))
                if key in seen or not os.path.isfile(path):
                    continue
                try:
                    if os.path.getsize(path) < MIN_REUSE_BYTES:
                        continue
                except OSError:
                    continue
                seen.add(key)
                found.append(path)
    return found


def hub_lfs_metadata(repo_id: str, revision: Optional[str], remote_path: str) -> Optional[tuple[int, str]]:
    """(size, sha256) published by the Hub for an LFS file, else None."""
    from huggingface_hub import HfApi

    try:
        infos = HfApi().get_paths_info(repo_id, [remote_path], revision=revision)
    except Exception:
        # A stale stored token makes public repos fail too; retry anonymously,
        # as hf_download_with_public_fallback does for downloads.
        infos = HfApi(token=False).get_paths_info(repo_id, [remote_path], revision=revision)
    for info in infos:
        lfs = getattr(info, "lfs", None)
        sha256 = getattr(lfs, "sha256", None) if lfs is not None else None
        size = getattr(lfs, "size", None) if lfs is not None else None
        if getattr(info, "path", None) == remote_path and isinstance(sha256, str) and type(size) is int:
            return size, sha256.lower()
    return None


def _sha256_file(path: str) -> Optional[str]:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _link(source: str, destination: str) -> bool:
    os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
    for make_link in (os.symlink, os.link):
        try:
            make_link(os.path.abspath(source), destination)
            return True
        except (OSError, NotImplementedError):
            continue
    return False


def reuse_verified_linked_file(
    repo_id: str,
    revision: Optional[str],
    remote_path: str,
    destination: str,
    roots: Sequence[str],
    local_name: Optional[str] = None,
    metadata: Optional[Callable[[str, Optional[str], str], Optional[tuple[int, str]]]] = None,
) -> Optional[str]:
    """Link a byte-identical file from a linked root to ``destination``.

    Returns the linked source path, or None when nothing was reused (the
    caller then downloads normally). Never raises for an unverifiable or
    unreachable source: reuse is an optimisation, not a requirement.
    """
    if not repo_id:
        return None
    if os.path.islink(destination) and not os.path.exists(destination):
        # An earlier reuse whose linked source has since been removed or
        # moved. Drop the dangling link so the replacement (reuse or
        # download) can never be written through it into another folder.
        try:
            os.unlink(destination)
        except OSError:
            return None
    if os.path.lexists(destination):
        return None
    remote_name = os.path.basename(remote_path)
    source_folder = os.path.dirname(remote_path)
    names = list(dict.fromkeys(n for n in (local_name, remote_name) if n))
    candidates = _candidate_paths(roots, names, source_folder)
    if not candidates:
        return None  # common case: no network request at all
    try:
        expected = (metadata or hub_lfs_metadata)(repo_id, revision, remote_path)
    except Exception as error:
        print(f"[Models] Could not verify linked copies of {remote_name} ({type(error).__name__}); downloading instead.")
        return None
    if expected is None:
        return None
    expected_size, expected_sha256 = expected
    for candidate in candidates:
        try:
            if os.path.getsize(candidate) != expected_size:
                continue
        except OSError:
            continue
        if _sha256_file(candidate) != expected_sha256:
            continue
        if _link(candidate, destination):
            print(f"[Models] Reusing {candidate} for {remote_name}: size and SHA-256 match {repo_id}; linked, not downloaded.")
            return candidate
        print(f"[Models] {candidate} matches {remote_name}, but a link could not be created; downloading instead.")
        return None
    return None
