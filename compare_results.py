"""Compare saved TwoFix runs with the five paper seeds."""
import argparse
import csv
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "docs/reference.csv"


def compare(folder, tolerance, require_all=False):
    with REFERENCE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    count = failures = 0
    for row in rows:
        name = row["dataset"] + ("_tscil" if row["version"] == "tscil" else "")
        seed = int(row["seed"])
        file = folder / f"{name}_seed{seed}.json"
        if not file.exists():
            if require_all:
                print(f"Missing {file.name}")
                failures += 1
            continue
        count += 1
        result = json.loads(file.read_text())
        if (result["dataset"] != row["dataset"] or result["seed"] != seed
                or (result["grabmyo_version"] or "") != row["version"]
                or result["class_order"] != list(map(int, row["class_order"].split()))):
            print(f"{file.name} metadata or class order differs")
            failures += 1
            continue
        gaps = [result[k] - float(row[k]) for k in ("average_accuracy", "average_forgetting")]
        ok = all(abs(d) <= tolerance for d in gaps)
        failures += int(not ok)
        print(f"{file.name:28} A_T {gaps[0]:+.5f}  F_T {gaps[1]:+.5f} pp  {'OK' if ok else 'DIFF'}")
    print(f"Compared {count} of {len(rows)} reference runs. Failures: {failures}.")
    return count > 0 and failures == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--tolerance", type=float, default=0.0001, help="absolute tolerance in percentage points")
    parser.add_argument("--require-all", action="store_true", help="also fail if any of the 30 results are absent")
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.out, args.tolerance, args.require_all) else 1)
