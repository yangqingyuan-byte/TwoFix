# TwoFix

**Beyond the first task: Two fixed views for replay-free class-incremental learning of time series**

TwoFix learns an encoder on the first two classes and pairs it with random convolution kernels. After the first task, both feature maps stay fixed. For each new class, the classifier updates the means and covariances in both views and combines their scores.

This repository contains the TwoFix runs for five datasets, the two GRABMyo configurations and the window audit from Appendix C. Baseline implementations, hyperparameter searches, raw recordings and model checkpoints are outside this release.

## Quick start

Use Python 3.10. We tested with PyTorch 2.5.1, CUDA 12.4 and an RTX 3090. For a specific CUDA build, install the matching [PyTorch wheel](https://pytorch.org/get-started/previous-versions/) before installing the remaining packages.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

The tests run on CPU with synthetic signals. For a first benchmark run, prepare UWave as described below and run from the repository root.

~~~bash
python main.py --dataset uwave --seeds 1
python compare_results.py
~~~

The default device is CUDA when available and CPU otherwise. Use --device cpu for a CPU run. For a single GPU, set CUDA_VISIBLE_DEVICES before running the command.

## Prepare the data

Download the processed UWave, UCI-HAR, DSA and WISDM files from the [TSCIL repository](https://github.com/zqiao11/TSCIL) or its [data folder](https://drive.google.com/drive/folders/1EFdD07myqmqHhRsjeQ83MdF8gHZXDWLR). Extract the directories under data/. Each directory should contain x_train.pkl, state_train.pkl, x_test.pkl and state_test.pkl. Only use pickle files from sources you trust. Follow the terms of the respective datasets.

~~~text
data/
  UWave/
  HAR_inertial/
  DailySports/
  WISDM/
  GRABMyo/         # rebuilt from raw recordings for Table 2
data-tscil/
  GRABMyo/         # optional TSCIL files for Appendix C
~~~

**GRABMyo has two sets of windows.** The main comparison uses rebuilt windows. Keep the archive from TSCIL separate. The two versions have matching labels and shapes, but most signal values differ. See [the conversion audit](docs/grabmyo.md) for the evidence and the second configuration.

For the main results, download Session1 of [GRABMyo 1.1.0](https://physionet.org/content/grabmyo/1.1.0/) into raw/Session1. With the AWS CLI installed, the first command below downloads just that session. Skip it if you already have the recordings.

~~~bash
aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/Session1 raw/Session1
python prepare_grabmyo.py --raw raw --out data/GRABMyo
~~~

## Reproduce the experiments

The default seeds are 1 through 5. Run one dataset at a time or use the following shell loop.

~~~bash
for dataset in uwave har dsa wisdm grabmyo; do
    python main.py --dataset "$dataset" --data data --out results
done
python compare_results.py --out results
~~~

The table reports the mean and sample standard deviation in percentage points over five class orders. Higher final average accuracy and lower forgetting are better.

| Dataset | Flag | Evaluated classes | Accuracy | Forgetting |
| --- | --- | ---: | ---: | ---: |
| UWave | uwave | 8 | 98.2 ± 0.1 | 0.8 ± 0.3 |
| UCI-HAR | har | 6 | 97.9 ± 0.6 | 1.3 ± 0.5 |
| DSA | dsa | 12 | 99.7 ± 0.2 | 0.1 ± 0.1 |
| WISDM | wisdm | 12 | 91.6 ± 0.7 | 3.7 ± 0.6 |
| GRABMyo (rebuilt) | grabmyo | 10 | 94.1 ± 1.0 | 2.8 ± 0.8 |

Each task introduces two classes. DSA, WISDM and GRABMyo reserve the first six shuffled classes for tuning. The released settings are fixed, so the runner skips those classes. It holds out 10% of each training class for early stopping, subject to integer rounding. The window splits on these three datasets can place a participant in both training and testing.

Each JSON file contains the seed, configuration, original class order, epoch count, triangular accuracy matrix and final metrics. Matrix row i evaluates tasks seen through step i. Entries for future tasks are zero placeholders. Final accuracy averages the last row over tasks. Forgetting averages the drop from each earlier task's best accuracy to its final accuracy. The stored value count treats symmetric covariance matrices as triangular. Actual allocated memory can be larger.

[Reference results](docs/reference.csv) give per-seed values for both GRABMyo variants and the other four datasets. The comparison script checks the class order and prints differences from the reference in percentage points. By default it checks available paper seeds and requires at least one matchable file. Add --require-all to require all 30 runs, including the optional TSCIL comparison. Numerical differences can arise across hardware and library versions.

## Code map

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Incremental training, evaluation and JSON export |
| [configs.py](configs.py) | Dataset settings and the second GRABMyo configuration |
| [twofix/data.py](twofix/data.py) | Seeded class orders and splits |
| [twofix/encoder.py](twofix/encoder.py) | First-task training, augmentations and feature extraction |
| [twofix/kernels.py](twofix/kernels.py) | Random convolution kernels |
| [twofix/classifier.py](twofix/classifier.py) | Class statistics and regularised discriminant scores |
| [prepare_grabmyo.py](prepare_grabmyo.py) | Binary conversion and channel checks |
| [audit_grabmyo.py](audit_grabmyo.py) | Independent WFDB comparison with the benchmark archive |

The benchmark runner loads all tasks and caches test features for evaluation. The classifier updates use only the current task's training data. Test features never enter the class statistics.
