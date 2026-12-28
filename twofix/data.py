"""Task streams with two new classes per task, as in the TSCIL benchmark."""
import hashlib
import random
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch

from .arrays import load_array

# name: (folder, number of classes, number of leading classes left out)
DATASETS = {
    "uwave": ("UWave", 8, 0),
    "har": ("HAR_inertial", 6, 0),
    "dsa": ("DailySports", 18, 6),
    "wisdm": ("WISDM", 18, 6),
    "grabmyo": ("GRABMyo", 16, 6),
}

Task = namedtuple("Task", "x_train y_train x_val y_val x_test y_test")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# Prefix fingerprints catch accidentally interchanged files without hard-coding
# the full output of a particular FFT implementation. The full check is separate.
_PREFIXES = {
    "train": {
        "rebuilt": "053f25ea38d27cb2618429fba056e3c50736f2ad920776b38e160a121c789507",
        "tscil": "5ec8d46f8f629aa2f64f7d9043ac5d8628544c99d6db042c93425cc601a1d51b",
    },
    "test": {
        "rebuilt": "23588684aa54e4776800785bd929c4e8a49571a1ff1712ac6b5440c266fff472",
        "tscil": "7bb7b3fc35fe0cc8ac89475fb8274e72c0f1161a2bc1773d202af7a74d3b116f",
    },
}


def check_grabmyo_version(x, split, expected):
    digest = hashlib.sha256(np.ascontiguousarray(x[:512], dtype="<f8")).hexdigest()
    for name, reference in _PREFIXES[split].items():
        if digest == reference and name != expected:
            raise ValueError(f"GRABMyo {split} matches {name}, expected {expected}. "
                             "Check --data and --grabmyo-version.")


def load_tasks(name, seed, root="data", grabmyo_version="rebuilt"):
    """Returns the class order and the list of tasks. Labels are positions in the class order.

    The seed determines the class order and the split of each class into 90 % training and 10 % validation series.
    """
    folder, n_classes, n_skip = DATASETS[name]
    path = Path(root) / folder
    x_train, y_train = load_array(path / "x_train.pkl"), load_array(path / "state_train.pkl").squeeze()
    x_test, y_test = load_array(path / "x_test.pkl"), load_array(path / "state_test.pkl").squeeze()

    for split, x, y in (("train", x_train, y_train), ("test", x_test, y_test)):
        if name == "grabmyo":
            check_grabmyo_version(x, split, grabmyo_version)
        if x.ndim != 3 or y.shape != (len(x),) or x.shape[1:] != x_train.shape[1:]:
            raise ValueError(f"Invalid {split} array shapes {x.shape}, {y.shape} in {path}")
        if not np.array_equal(np.unique(y), np.arange(n_classes)):
            raise ValueError(f"Expected {n_classes} zero-based classes in {path} ({split})")

    set_seed(seed)
    order = np.arange(n_classes)
    np.random.shuffle(order)
    order = order[n_skip:].tolist()

    tasks = []
    for first in range(0, len(order), 2):
        labels = (first, first + 1)
        train, val = [], []
        for label in labels:
            index = np.where(y_train == order[label])[0]
            index = index[torch.randperm(len(index)).numpy()]
            cut = int(0.9 * len(index))
            train.append((index[:cut], label))
            val.append((index[cut:], label))
        test = np.where(np.isin(y_test, [order[label] for label in labels]))[0]
        y_task = np.where(y_test[test] == order[first], first, first + 1)
        tasks.append(Task(*_select(x_train, train), *_select(x_train, val), x_test[test], y_task))
    return order, tasks


def _select(x, parts):
    index = np.concatenate([i for i, _ in parts])
    return x[index], np.concatenate([np.full(len(i), label) for i, label in parts])
