# Reproducing the GRABMyo comparison

The main experiments use windows rebuilt from the original recordings. Appendix C also evaluates the windows in the [TSCIL data archive](https://drive.google.com/file/d/1w0mDXTOy_Xj4XBHFn_GyKQCb0frdG5Wr/view). The two sets have the same shapes, labels and split. Use separate directories.

## Run the two configurations

Run the following from the repository root. See [data preparation](../README.md#prepare-the-data) for the rebuilt files. For the second command, extract the TSCIL archive so that data-tscil/GRABMyo/x_train.pkl exists.

~~~bash
python main.py --dataset grabmyo --data data --grabmyo-version rebuilt
python main.py --dataset grabmyo --data data-tscil --grabmyo-version tscil
python compare_results.py --out results
~~~

The flag selects a fixed configuration. It does not download, convert or move data. The loader recognises known mismatches using SHA-256 fingerprints of the first 512 windows in each split. Unknown fingerprints are allowed because resampling can differ across library builds. Run the full audit below to verify the files.

| Setting | Rebuilt | TSCIL |
| --- | --- | --- |
| Input normalisation | Layer norm | None |
| Encoder features | Temporal means | Means and standard deviations |
| Encoder log-determinant weight | 0 | 1 |
| Kernel score weight | 1 | 4 |
| Output prefix | grabmyo_seed | grabmyo_tscil_seed |
| TwoFix accuracy, five orders | 94.1 ± 1.0 | 90.7 ± 0.4 |
| TS-ACL-SPEC accuracy in our comparison | 91.9 ± 1.6 | 94.2 ± 0.7 |

Both methods were tuned separately for each version. The ranking reverses for all five matched class orders. The change in the mean accuracy gap is 5.6 percentage points using unrounded results. It includes the effect of retuning. The comparison above reports baseline results from the study. This repository runs TwoFix only.

## Reconstruct the conversion

The [GRABMyo 1.1.0 release notes](https://physionet.org/content/grabmyo/1.1.0/#release-notes) document errors in two withdrawn MATLAB scripts. The [earlier reader](https://physionet.org/content/grabmyo/1.0.2/rdwfdb.m) opens binary files in text mode. Under [Windows text-mode semantics](https://www.mathworks.com/help/matlab/ref/fopen.html), reading the byte sequence 0D 0A removes 0D. Removing a byte can change how the reader groups bytes into 16-bit integers.

Use the original ZIP, not a repacked copy. The audit validates its SHA-256 digest before loading the NumPy arrays. The check reads all signals and several large arrays into memory. Allow about 8 GB of available RAM. No GPU is needed.

~~~bash
python -m pip install -r requirements-audit.txt
python audit_grabmyo.py --raw raw --archive GRABMyo.zip --rebuilt data/GRABMyo
~~~

The audit reads the 4,816 non-rest trials in session 1 using WFDB and separately simulates the byte substitution. It compares channel checksums against the headers, selects 28 channels, resamples each trial to 1,280 points and forms ten windows of 128 points. It restores the original order using the [benchmark split](https://github.com/zqiao11/TSCIL/blob/1e7dec246200d905e17a5b87c6bd0527cca47ea0/data/grabmyo.py).

| Paths compared | Exactly equal windows (out of 48,160) | Maximum absolute difference (mV) |
| --- | ---: | ---: |
| WFDB and rebuilt | 48,160 | 0 |
| Text simulation and TSCIL | 48,160 | 0 |
| WFDB and TSCIL | 10 | 5.586 |

An exact match requires equality at all 128 × 28 positions. Binary reading passes all 154,112 channel checks. The simulation passes 35. The only trial with no 0D 0A pair contains all ten common windows. See [the complete reference output](audit_reference.json).

This experiment identifies a byte operation sufficient to reproduce the released windows. It cannot establish which operating system, program or command originally produced them, or which files other studies used.
