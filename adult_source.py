"""Read and validate the exact Adult ARFF used for the frozen input design."""

import hashlib
import json

from runtime import ROOT, require

BASE = ROOT / "inputs"
SOURCE = BASE / "adult.arff"
SHA = "77aa1703717a29f0b5642e94c3ba1defd2486f0b34d4d8eccc1b37a5f7d226b0"
SCHEMA = dict(zip(
    "age workclass fnlwgt education education-num marital-status occupation relationship race sex capital-gain capital-loss hours-per-week native-country".split(),
    "int64 object int64 object int64 object object object object object int64 int64 int64 object".split(), strict=True))


def source(dataset=SOURCE):
    meta = json.loads((BASE / "openml-1590.json").read_bytes())["data_set_description"]
    raw = dataset.read_bytes()
    require((meta["id"], meta["version"], meta["file_id"], meta["default_target_attribute"]) ==
            ("1590", "2", "1595261", "class") and hashlib.md5(raw).hexdigest() == meta["md5_checksum"] and
            hashlib.sha256(raw).hexdigest() == SHA, "OpenML metadata or checksums differ")
    header, body = raw.decode().split("@data", 1)
    attributes = [line.split(maxsplit=2)[1:] for line in header.splitlines() if line.lower().startswith("@attribute ")]
    require([name for name, _ in attributes] == [*SCHEMA, "class"] and
            all((kind == "numeric") == (SCHEMA[name] == "int64") for name, kind in attributes[:-1]) and
            [v.strip() for v in attributes[-1][1].strip("{} ").split(",")] == [">50K", "<=50K"],
            "Official ARFF schema differs")
    lines = [line for line in body.splitlines() if line.strip() and not line.startswith("%")]
    require(len(lines) == 48842, "Unexpected number of rows")
    return meta, lines


def label(line):
    return {">50K": 1, "<=50K": 0}[line.rsplit(",", 1)[1].strip()]
