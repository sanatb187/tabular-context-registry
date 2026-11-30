"""Reconstruct the frozen labeled contexts and the label-blind row-190 query."""

import csv
import hashlib

from adult_source import BASE, SCHEMA, SHA, label, source
from context_registry import content_hash, verify_manifest
from runtime import canonical, fingerprint, read, require


def features(line):
    values = next(csv.reader([line.rsplit(",", 1)[0]]))
    return [int(value) if dtype == "int64" else value.strip()
            for value, dtype in zip(values, SCHEMA.values(), strict=True)]


def frame(ids, rows):
    import pandas as pd

    return pd.DataFrame(rows, index=ids, columns=list(SCHEMA)).astype(SCHEMA)


def frozen_digest(body):
    return hashlib.sha256((canonical(body) + "\n").encode()).hexdigest()


def load_study(dataset, *, cohort=False):
    study = read(BASE / "study.json")
    _, lines = source(dataset)
    split = read(BASE / "split.json")
    ids = study["evaluation_ids"]
    require(study["source_sha256"] == SHA and study["ordered_schema"] == [list(item) for item in SCHEMA.items()]
            and fingerprint(study["ordered_schema"]) == study["schema_sha256"], "Source or typed schema differs")
    require({key: fingerprint(values) for key, values in split.items()} == study["split_sha256"],
            "Frozen split differs")
    require(len(ids) == len(set(ids)) == 512 and fingerprint(ids) == study["evaluation_sha256"]
            and ids[0] == study["smoke_row_id"] == 190 and set(ids) <= set(split["sealed"]),
            "Confirmation cohort differs")
    rows = [features(lines[row_id]) for row_id in ids]
    require(frozen_digest(dict(ordered_ids=ids, rows=rows)) == study["input_sha256"],
            "Frozen confirmation features differ")
    require(set(study["contexts"]) == {"A", "B", "C"}, "Frozen context arms differ")
    query = frame(ids, rows) if cohort else frame(ids[:1], rows[:1])
    return study, lines, split, query


def context_template(study, arm):
    uri = study["contexts"][arm]["uri"]
    name = uri.split("/")[1]
    template = (BASE / "prompts" / f"{name}.json").read_bytes().decode()
    pin = read(BASE / "pins" / f"{name}.json")
    verify_manifest(template, uri, pin)
    return template, pin


def reconstruct(study, arm, lines, split, pin, manifest):
    import pandas as pd

    ids = study["contexts"][arm]["ids"]
    require(len(ids) == len(set(ids)) == 250 and fingerprint(ids) == manifest["ordered_ids_sha256"]
            and set(ids) <= set(split["history"]) and not set(ids) & set(study["evaluation_ids"]),
            "Frozen context IDs differ")
    rows = [features(lines[row_id]) for row_id in ids]
    labels = [label(lines[row_id]) for row_id in ids]
    x = frame(ids, rows)
    y = pd.Series(labels, index=ids, name="class", dtype="int64")
    require(sum(labels) == study["contexts"][arm]["positive"] == dict(A=42, B=60, C=60)[arm],
            "Context positive count differs")
    require(content_hash(x, y) == pin["content_sha256"], "Reconstructed context content differs")
    frozen = dict(content_sha256=pin["content_sha256"], labels=labels, ordered_ids=ids, rows=rows)
    require(frozen_digest(frozen) == manifest["file_sha256"], "Reconstructed context bytes differ")
    return x, y
