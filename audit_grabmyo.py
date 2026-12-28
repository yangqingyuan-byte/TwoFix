"""Reproduce the GRABMyo window comparisons in Appendix C without training."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.signal import resample
from sklearn.model_selection import train_test_split

from twofix.arrays import load_array, read_array

ARCHIVE_SHA256 = "54efeb44f9ae668b3022ac28969d30dcbaf0827bff9c8d3abfbe8b8b649b761b"
CHANNELS = [f"F{i}" for i in range(1, 17)] + [f"W{i}" for i in range(1, 13)]


def load_windows(archive, rebuilt):
    """Undo the benchmark permutation so adjacent groups of ten refer to one trial."""
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive differs from the TSCIL release examined in the paper.")

    labels = np.tile(np.repeat(np.arange(16), 10), 43 * 7)
    indices = train_test_split(np.arange(len(labels)), stratify=labels, test_size=0.25, random_state=0)
    released = np.empty((len(labels), 128, 28))
    binary = np.empty_like(released)
    with zipfile.ZipFile(archive) as z:
        for split, idx in zip(("train", "test"), indices):
            for field in ("state", "x"):
                name = f"{field}_{split}.pkl"
                with z.open("GRABMyo/" + name) as stream:
                    a = read_array(stream)
                b = load_array(rebuilt / name)
                if field == "state":
                    if not (np.array_equal(a, labels[idx]) and np.array_equal(a, b)):
                        raise ValueError(f"Different labels or ordering in {name}")
                else:
                    if a.shape != b.shape or a.shape != (len(idx), 128, 28):
                        raise ValueError(f"Unexpected dimensions in {name}")
                    released[idx], binary[idx] = a, b
                del a, b
    return released, binary


def decode(data):
    # Drop an incomplete final int16 and pad only the last partial 32-channel frame.
    integers = np.frombuffer(data, dtype="<i2", count=len(data) // 2)
    return np.pad(integers, (0, -len(integers) % 32)).reshape(-1, 32)


def windows(signal):
    return resample(np.nan_to_num(signal), 1280, axis=0).reshape(10, 128, 28)


def audit(raw, archive, rebuilt):
    import wfdb

    released, binary = load_windows(archive, rebuilt)
    pairs = ("wfdb_vs_rebuilt", "text_vs_tscil", "wfdb_vs_tscil")
    matches = dict.fromkeys(pairs, 0)
    max_diff = dict.fromkeys(pairs, 0.0)
    checks = {"binary": 0, "text": 0}
    rms = []
    untouched = []
    changed = 0
    for r in range(len(released) // 10):
        subject, remainder = divmod(r, 7 * 16)
        trial, gesture = divmod(remainder, 16)
        prefix = f"session1_participant{subject + 1}"
        path = raw / "Session1" / prefix / f"{prefix}_gesture{gesture + 1}_trial{trial + 1}"
        data = path.with_suffix(".dat").read_bytes()
        record = wfdb.rdrecord(str(path))
        if record.fs != 2048 or record.p_signal.shape != (10240, 32):
            raise ValueError(f"Unexpected record format in {path.name}")
        indices = [record.sig_name.index(c) for c in CHANNELS]
        good = windows(record.p_signal[:, indices])

        translated = data.replace(b"\r\n", b"\n")
        if translated == data:
            untouched.append(path.name)
        digital = decode(translated)
        for key, values in (("binary", decode(data)), ("text", digital)):
            checks[key] += int(np.sum((values.sum(0) - record.checksum) % 65536 == 0))
        simulated = digital.astype(float)
        simulated[digital == -32768] = np.nan
        text = windows(((simulated - record.baseline) / record.adc_gain)[:, indices])
        sl = slice(10 * r, 10 * r + 10)
        changed += int(not np.array_equal(good, released[sl]))
        rms.extend(np.sqrt(np.mean((good - released[sl]) ** 2, axis=(1, 2))))
        comparisons = [(good, binary[sl]), (text, released[sl]), (good, released[sl])]
        for key, (a, b) in zip(pairs, comparisons):
            matches[key] += int(np.all(a == b, axis=(1, 2)).sum())
            max_diff[key] = max(max_diff[key], float(np.max(np.abs(a - b))))

    return dict(windows=len(released), exact_matches=matches, max_abs_diff_mv=max_diff,
                changed_trials=changed, trials_without_crlf=untouched, channel_checks_passed=checks,
                median_window_rms_mv=float(np.median(rms)),
                rms_above_0_01_mv=int(np.sum(np.asarray(rms) > 0.01)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="directory containing Session1")
    parser.add_argument("--archive", type=Path, required=True, help="original TSCIL GRABMyo.zip")
    parser.add_argument("--rebuilt", type=Path, default=Path("data/GRABMyo"))
    args = parser.parse_args()
    print(json.dumps(audit(args.raw, args.archive, args.rebuilt), indent=2))
