"""Readers shared by the experiments and the GRABMyo audit.

Only use trusted dataset files. Restricting pickle globals is an extra check,
not a general-purpose sandbox.
"""
import pickle
import numpy as np


class _ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        # Both NumPy 1.x and 2.x pickles occur in the benchmark.
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return super().find_class(module, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {
            "_reconstruct", "scalar"
        }:
            return super().find_class(module, name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected constructor: {module}.{name}")


def read_array(stream):
    x = np.asarray(_ArrayReader(stream).load())
    if x.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric dataset array")
    return x


def load_array(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See the data layout in README.md and check --data.")
    with path.open("rb") as stream:
        return read_array(stream)
