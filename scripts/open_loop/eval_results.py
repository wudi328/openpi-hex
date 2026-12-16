"""Round-trip checked evaluation artifacts."""

import json

import numpy as np


def save_arrays(path, **arrays):
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in arrays.items():
            if saved[key].dtype != value.dtype:
                raise ValueError(f"Changed dtype: {key}")
            np.testing.assert_array_equal(saved[key], value)


def save_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if json.loads(path.read_text(encoding="utf-8")) != report:
        raise ValueError("JSON round-trip failed")
