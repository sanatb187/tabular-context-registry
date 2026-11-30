"""Pinned TabICLv2 adapter for one labeled context at a time."""

import inspect
from time import perf_counter
from weakref import ref

from runtime import digest, require

IDENTITY = {
    "source_commit": "0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3",
    "package_version": "2.2.0",
    "repository": "jingang/TabICL",
    "revision": "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
    "filename": "tabicl-classifier-v2-20260212.ckpt",
    "size": 110368038,
    "sha256": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
}
OPTIONS = dict(device="cpu", use_amp=False, use_fa3=False, offload_mode=False, kv_cache="kv",
               n_estimators=1, norm_methods=["none"], feat_shuffle_method="none",
               class_shuffle_method="none", random_state=42, batch_size=1, allow_auto_download=False,
               checkpoint_version=IDENTITY["filename"])


def verify_checkpoint(path):
    require(path.is_file() and path.stat().st_size == IDENTITY["size"] and digest(path) == IDENTITY["sha256"],
            "Checkpoint size or SHA-256 differs")


def make_classifier(classifier, checkpoint, times):
    params = inspect.signature(classifier).parameters
    require(set(OPTIONS) | {"model_path", "softmax_temperature"} <= params.keys(),
            "Pinned classifier API lacks a required option")
    require(params["softmax_temperature"].default == 0.9, "Pinned default temperature differs")
    require(all(callable(getattr(classifier, name, None)) for name in ("_load_model", "_build_kv_cache")),
            "Pinned loading or cache timing hook differs")

    class TimedClassifier(classifier):
        def _load_model(self):
            start = perf_counter()
            super()._load_model()
            times["model_load_seconds"] = perf_counter() - start

        def _build_kv_cache(self):
            start = perf_counter()
            super()._build_kv_cache()
            times["kv_cache_build_seconds"] = perf_counter() - start

    estimator = TimedClassifier(model_path=checkpoint, **OPTIONS)
    resolved = estimator.get_params(deep=False)
    require(all(resolved[key] == value for key, value in OPTIONS.items()) and
            resolved["model_path"] == checkpoint and resolved["softmax_temperature"] == 0.9,
            "Resolved classifier options differ")
    return estimator


def positive_probability(classes, values):
    import numpy as np

    classes, values = np.asarray(classes), np.asarray(values)
    require(classes.shape == (2,) and set(classes.tolist()) == {0, 1}, "Expected binary classes 0 and 1")
    require(values.shape == (1, 2) and np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
            and np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6), "Invalid prediction probabilities")
    return float(values[0, np.flatnonzero(classes == 1)[0]])


def release_refs(estimator):
    require(estimator.cache_mode_ == "kv" and bool(estimator.model_kv_cache_), "Expected a live KV cache")
    return [ref(estimator), ref(estimator.model_), *map(ref, estimator.model_kv_cache_.values())]
