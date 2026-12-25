# TwoFix

Code for class-incremental learning of time series. More documentation will follow.

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.5.1.

## Data

The datasets are not included. Put them into `data/`.

- UWave, UCI-HAR, DSA, WISDM: download the processed files that the [TSCIL benchmark](https://github.com/zqiao11/TSCIL) provides and unzip them (folders `UWave`, `HAR_inertial`, `DailySports`, `WISDM`).
- GRABMyo: download session 1 of the [recordings](https://physionet.org/content/grabmyo/1.1.0/) (3.4 GB) and convert it:

```
aws s3 sync --no-sign-request s3://physionet-open/grabmyo/1.1.0/Session1 raw/Session1
python prepare_grabmyo.py --raw raw --out data/GRABMyo
```

## Usage

```
python main.py --dataset uwave --seeds 1 2 3 4 5
```

Datasets: `uwave`, `har`, `dsa`, `wisdm`, `grabmyo`. The results are written to `results/`.
