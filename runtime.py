"""Path defaults and deterministic encoding shared by the two workflows."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def canonical(body):
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(body):
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic(path, body):
    """Publish complete bytes exclusively, even if the worker stops mid-write."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        name = Path(stream.name)
        try:
            stream.write((canonical(body) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
            os.link(name, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            name.unlink()
