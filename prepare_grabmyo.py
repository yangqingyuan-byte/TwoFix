"""Turns the GRABMyo recordings into training and test windows.

    python prepare_grabmyo.py --raw PATH_TO_GRABMYO --out data/GRABMyo

Session 1, 16 gestures, 28 channels (forearm and wrist), resampled to 256 Hz, windows of 0.5 s without overlap,
random split into 75 % training and 25 % test windows per gesture.
"""
import argparse
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample
from sklearn.model_selection import train_test_split

N_PARTICIPANTS, N_TRIALS, N_GESTURES = 43, 7, 16
CHANNELS = list(range(16)) + [17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30]  # without the four unused channels
RATE, SECONDS, WINDOW = 256, 5, 128


def read_record(path):
    """Reads one WFDB record (format 16) and compares it with the first values and the checksums in its header."""
    header = Path(f"{path}.hea").read_text().splitlines()
    n_signals, n_samples = int(header[0].split()[1]), int(header[0].split()[3])
    signals = [line.split() for line in header[1:1 + n_signals]]
    digital = np.fromfile(f"{path}.dat", dtype="<i2").reshape(n_samples, n_signals).astype(np.int64)
    first, checksum = (np.array([int(s[i]) for s in signals]) for i in (5, 6))
    if (digital[0] != first).any() or ((digital.sum(0) - checksum) % 65536).any():
        raise ValueError(f"checksum mismatch: {path}")
    gain = np.array([float(re.match(r"[\d.eE+-]+", s[2]).group()) for s in signals])
    baseline = np.array([int(re.search(r"\((-?\d+)\)", s[2]).group(1)) for s in signals])
    signal = (digital - baseline) / gain
    signal[digital == -32768] = np.nan  # WFDB format 16 missing sample
    return signal


def participant(root, p):
    name = f"session1_participant{p}"
    windows = []
    for trial in range(1, N_TRIALS + 1):
        for gesture in range(1, N_GESTURES + 1):
            x = read_record(Path(root) / "Session1" / name / f"{name}_gesture{gesture}_trial{trial}")[:, CHANNELS]
            windows.append(resample(np.nan_to_num(x), RATE * SECONDS).reshape(-1, WINDOW, len(CHANNELS)))
    return np.concatenate(windows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="folder that contains Session1")
    parser.add_argument("--out", default="data/GRABMyo")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    out = Path(args.out)
    if not (Path(args.raw) / "Session1").is_dir():
        parser.error("--raw must contain the Session1 directory")
    if out.exists() and any(out.glob("*.pkl")):
        parser.error(f"{out} already contains pickle files. Use a separate --out directory.")

    people = range(1, N_PARTICIPANTS + 1)
    with ProcessPoolExecutor(args.workers) as pool:
        x = np.concatenate(list(pool.map(participant, [args.raw] * len(people), people)))
    n_windows = RATE * SECONDS // WINDOW
    y = np.tile(np.repeat(np.arange(N_GESTURES, dtype=float), n_windows), N_PARTICIPANTS * N_TRIALS)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0, stratify=y)

    out.mkdir(parents=True, exist_ok=True)
    for name, array in dict(x_train=x_train, x_test=x_test, state_train=y_train, state_test=y_test).items():
        with open(out / f"{name}.pkl", "wb") as f:
            pickle.dump(array, f, protocol=4)
        print(name, array.shape)


if __name__ == "__main__":
    main()
