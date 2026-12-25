"""Task streams with two new classes per task, as in the TSCIL benchmark."""
import pickle
import random
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch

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


def _read(path):
    with open(path, "rb") as f:
        return np.asarray(pickle.load(f))


def load_tasks(name, seed, root="data"):
    """Returns the class order and the list of tasks. Labels are positions in the class order.

    The seed determines the class order and the split of each class into 90 % training and 10 % validation series.
    """
    folder, n_classes, n_skip = DATASETS[name]
    path = Path(root) / folder
    x_train, y_train = _read(path / "x_train.pkl"), _read(path / "state_train.pkl").squeeze()
    x_test, y_test = _read(path / "x_test.pkl"), _read(path / "state_test.pkl").squeeze()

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
