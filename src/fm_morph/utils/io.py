"""Atomic file writes and content digests.

JSON artefacts are written through a temporary file and replaced, and the
temporary file is made world-readable before the replace so a released
artefact is not left owner-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def digest_tensors(tensors: dict[str, Any]) -> str:
    """Digest tensor payloads rather than container bytes.

    ``torch.save`` embeds container metadata, so a file hash of a checkpoint
    changes on every write even when the payload is identical.
    """
    import torch

    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name]
        digest.update(name.encode("utf-8"))
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(str(array.dtype).encode("utf-8"))
            digest.update(str(array.shape).encode("utf-8"))
            digest.update(array.tobytes())
        else:
            digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def write_bytes_atomic(path: pathlib.Path, payload: bytes, mode: int = 0o644) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return sha256_bytes(payload)


def write_text_atomic(path: pathlib.Path, text: str) -> str:
    return write_bytes_atomic(path, text.encode("utf-8"))


def write_json_atomic(path: pathlib.Path, payload: Any) -> str:
    return write_text_atomic(path, json.dumps(payload, indent=2) + "\n")


def read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def count_lines(path: pathlib.Path) -> int:
    return path.read_bytes().decode("utf-8").count("\n") + 1
