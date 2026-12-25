"""Learns the classes of a dataset two at a time and reports the accuracy.

    python main.py --dataset uwave --seeds 1 2 3 4 5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs import CONFIGS
from twofix import ClassStatistics, RandomKernels, load_tasks, train_encoder


def run(dataset, seed, root, device):
    cfg = CONFIGS[dataset]
    order, tasks = load_tasks(dataset, seed, root)

    encoder, epochs = train_encoder(tasks[0], cfg["train"], device)
    kernels = RandomKernels(tasks[0].x_train, cfg["n_kernels"], seed=31 * seed, device=device)
    maps = [encoder.features, kernels.features]
    statistics = [ClassStatistics(**cfg["encoder_view"]), ClassStatistics(**cfg["kernel_view"])]
    weights = [1, cfg["weight"]]

    accuracy = np.zeros((len(tasks), len(tasks)))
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
        dataset=dataset, seed=seed, class_order=order, epochs=epochs, accuracy=accuracy.round(4).tolist(),
        average_accuracy=final.mean(), average_forgetting=(accuracy.max(0) - final)[:-1].mean(),
        stored_values=sum(s.size() for s in statistics))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=CONFIGS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--data", default="data", help="folder with the prepared datasets")
    parser.add_argument("--out", default="results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.seeds:
        print(f"{args.dataset}, seed {seed}")
        results.append(run(args.dataset, seed, args.data, args.device))
        (out / f"{args.dataset}_seed{seed}.json").write_text(json.dumps(results[-1], indent=1))
        print("  average accuracy {average_accuracy:.2f}, average forgetting {average_forgetting:.2f}".format(**results[-1]))
    for key in ("average_accuracy", "average_forgetting"):
        values = [r[key] for r in results]
        spread = f" +- {np.std(values, ddof=1):.2f}" if len(values) > 1 else ""
        print(f"{key.replace('_', ' ')}: {np.mean(values):.2f}{spread} ({len(values)} seeds)")


if __name__ == "__main__":
    main()
