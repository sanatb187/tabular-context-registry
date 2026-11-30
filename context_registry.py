"""Resolve a numbered context manifest and verify it against an independent pin."""

import hashlib
import json
import re

from runtime import fingerprint, require


def content_hash(x, y):
    require(x.index.is_unique and y.index.is_unique and x.index.equals(y.index),
            "Context features and labels must have matching, unique row indices")
    return fingerprint({
        "schema_version": 1,
        "features": [[name, str(dtype)] for name, dtype in x.dtypes.items()],
        "label": [y.name, str(y.dtype)],
        "ordered_rows": list(zip(x.index.tolist(), x.itertuples(index=False, name=None),
                                 y.tolist(), strict=True)),
    })


def verify_manifest(template, uri, pin):
    match = re.fullmatch(r"prompts:/([a-z0-9_]+)/([1-9][0-9]*)", uri)
    require(match is not None and pin["uri"] == uri, "Expected an independently pinned numeric prompt version")
    require(hashlib.sha256(template.encode("utf-8")).hexdigest() == pin["manifest_sha256"],
            "Registered manifest SHA-256 mismatch")
    manifest = json.loads(template)
    require(manifest["schema_version"] == 1 and manifest["name"] == match[1] and
            manifest["content_sha256"] == pin["content_sha256"], "Manifest identity differs")
    return manifest


def load_manifest(mlflow, uri, pin):
    prompt = mlflow.genai.load_prompt(uri, link_to_model=False, cache_ttl_seconds=0)
    require(prompt is not None, f"Missing registered manifest {uri}")
    return verify_manifest(prompt.template, uri, pin)
