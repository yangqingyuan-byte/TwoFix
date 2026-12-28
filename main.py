"""Learns the classes of a dataset two at a time and reports the accuracy.

    python main.py --dataset uwave --seeds 1 2 3 4 5
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from configs import CONFIGS, GRABMYO_TSCIL
from twofix import ClassStatistics, RandomKernels, load_tasks, train_encoder


def run(dataset, seed, root, device, grabmyo_version=None):
    if grabmyo_version not in (None, "rebuilt", "tscil"):
        raise ValueError("Unknown GRABMyo version")
    if grabmyo_version is not None and dataset != "grabmyo":
        raise ValueError("--grabmyo-version applies only to GRABMyo")
    cfg = GRABMYO_TSCIL if grabmyo_version == "tscil" else CONFIGS[dataset]
    order, tasks = load_tasks(dataset, seed, root, grabmyo_version or "rebuilt")

    encoder, epochs = train_encoder(tasks[0], cfg["train"], device)
    kernels = RandomKernels(tasks[0].x_train, cfg["n_kernels"], seed=31 * seed, device=device)
    encode = partial(encoder.features, include_std=cfg.get("include_std", False))
    maps = [encode, kernels.features]
    statistics = [ClassStatistics(**cfg["encoder_view"]), ClassStatistics(**cfg["kernel_view"])]
    weights = [1, cfg["weight"]]

    accuracy = np.zeros((len(tasks), len(tasks)))
    # Test features are cached for evaluation only. They never update the classifier.
    test = [[] for _ in maps]
    for t, task in enumerate(tasks):
        for features, stats, seen in zip(maps, statistics, test):
            f = features(task.x_train)
            for label in np.unique(task.y_train):
                stats.add_class(f[torch.as_tensor(task.y_train == label, device=device)])
            seen.append(features(task.x_test))
        score = sum(w * stats.scores(torch.cat(seen)) for w, stats, seen in zip(weights, statistics, test))
        correct = score.argmax(1).cpu().numpy() == np.concatenate([p.y_test for p in tasks[:t + 1]])
        ends = np.cumsum([len(p.y_test) for p in tasks[:t + 1]])
        accuracy[t, :t + 1] = [100 * part.mean() for part in np.split(correct, ends[:-1])]
        print(f"  task {t + 1}: " + " ".join(f"{a:6.2f}" for a in accuracy[t, :t + 1]))

    final = accuracy[-1]
    return dict(
        dataset=dataset, settings=cfg, device=str(device), torch_version=str(torch.__version__),
        grabmyo_version=(grabmyo_version or "rebuilt") if dataset == "grabmyo" else None,
        seed=seed, class_order=order, epochs=epochs, accuracy=accuracy.round(4).tolist(),
        average_accuracy=final.mean(), average_forgetting=(accuracy.max(0) - final)[:-1].mean(),
        stored_values=sum(s.size() for s in statistics))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=CONFIGS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--data", default="data", help="folder with the prepared datasets")
    parser.add_argument("--out", default="results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--grabmyo-version", choices=("rebuilt", "tscil"),
                        help="choose the GRABMyo settings matching --data (default: rebuilt)")
    args = parser.parse_args()
    if args.grabmyo_version and args.dataset != "grabmyo":
        parser.error("--grabmyo-version requires --dataset grabmyo")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate seeds would overweight runs")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    name = "grabmyo_tscil" if args.grabmyo_version == "tscil" else args.dataset

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.seeds:
        print(f"{name}, seed {seed}")
        results.append(run(args.dataset, seed, args.data, args.device, args.grabmyo_version))
        (out / f"{name}_seed{seed}.json").write_text(json.dumps(results[-1], indent=1))
        print("  average accuracy {average_accuracy:.2f}, average forgetting {average_forgetting:.2f}".format(**results[-1]))
    unit = "seed" if len(results) == 1 else "seeds"
    for key in ("average_accuracy", "average_forgetting"):
        values = [r[key] for r in results]
        spread = f" +- {np.std(values, ddof=1):.2f}" if len(values) > 1 else ""
        print(f"{key.replace('_', ' ')}: {np.mean(values):.2f}{spread} ({len(values)} {unit})")


if __name__ == "__main__":
    main()
