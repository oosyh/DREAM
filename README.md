# DREAM · ICLR 2027

**[Beyond Summaries: Learning to Read Local Evidence for Incomplete Multimodal Sentiment Analysis](https://openreview.net/forum?id=xxeuDaxOaS)**

Yuhao Shi, Shengjie Zhao, Hang Zhong, Yu Wang

[Project page](https://oosyh.github.io/DREAM/) · [Paper](https://openreview.net/pdf?id=xxeuDaxOaS) · [Checkpoints](#checkpoints) · [Quick evaluation](#quick-evaluation) · [Reproduction guide](REPRODUCING.md) · [Citation](#citation)

Two utterances can lose the same fraction of their words and retain very different evidence. Losing *not* in “not good” can change the prediction entirely. DREAM learns which local cues matter by measuring the change in task loss after erasing equally sized regions of an incomplete input. It uses these estimates to separate local detail from global summaries and to decide what information each modality should read from the others. Erasures are used only during training. Inference takes a single forward pass.

[![DREAM encodes three streams, learns multiscale local evidence and reads it across modalities.](docs/assets/framework.png)](https://oosyh.github.io/DREAM/#method)

## Main results

Each run averages ten missing rates from 0% to 90% in steps of 10 percentage points. We report the mean and sample standard deviation of those averages across seeds 1111, 1112 and 1113.

| Dataset | Acc-2 ↑ | F1 ↑ | MAE ↓ | Corr ↑ |
|:--|--:|--:|--:|--:|
| MOSI | 73.37 ± 1.04 | 73.14 ± 1.04 | 1.018 ± 0.028 | 0.561 ± 0.020 |
| MOSEI | 78.55 ± 0.16 | 77.69 ± 0.39 | 0.648 ± 0.007 | 0.609 ± 0.009 |
| CH-SIMS | 77.94 ± 1.75 | 77.37 ± 1.39 | 0.442 ± 0.008 | 0.559 ± 0.021 |

Acc-2 and F1 are percentages. For MOSI and MOSEI, these columns exclude neutral targets (Acc-2⁻ and F1⁻). The [interactive results](https://oosyh.github.io/DREAM/#results) include both neutral-label conventions, fine-grained metrics, per-rate variability and the single released seed. [Download the per-rate CSV](docs/assets/performance.csv).

## Setup

Run commands from the repository root. The paper environment used Python 3.9.18, PyTorch 2.2.2 with CUDA 12.1, and Transformers 4.30.0. Use a fresh Python environment.

```bash
git clone https://github.com/oosyh/DREAM.git
cd DREAM
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

In PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. For CPU evaluation on Linux or Windows, replace `cu121` with `cpu` in the PyTorch installation command and add `--device cpu` to the evaluation command.

### Data

Obtain the **unaligned, processed** feature file for your dataset from the [MMSA dataset instructions](https://github.com/thuiar/MMSA#2-datasets). Check its published SHA-256 before opening it. The loader reads pickle files, so use only trusted sources.

| Dataset | File in the MMSA package | Default local path | Test size |
|:--|:--|:--|--:|
| MOSI | `MOSI/Processed/unaligned_50.pkl` | `data/mosi/unaligned_50.pkl` | 686 |
| MOSEI | `MOSEI/Processed/unaligned_50.pkl` | `data/mosei/unaligned_50.pkl` | 4,659 |
| CH-SIMS | `SIMS/Processed/unaligned_39.pkl` | `data/sims/unaligned_39.pkl` | 457 |

You can also pass `--data-path /path/to/file.pkl`. The loader masks the input features at runtime. Keep the original split order, sequence lengths and padding. No raw video processing or separate tokenizer is needed.

## Checkpoints

Download individual files below or open the [Google Drive folder](https://drive.google.com/drive/folders/1ARsOLpGLujCNA5h2R0pui4McoEycJvov). Save the files under `weights/` with their original names.

Each file contains the complete DREAM model, including fine-tuned BERT. You only need the corresponding dataset to evaluate it. These are the original validation-selected **seed 1111** checkpoints, exported as Safetensors. The single-seed scores below are ten-rate averages from the archived runs. The main results above include two additional seeds.

| Dataset | Checkpoint | Epoch | Size | Acc-2 ↑ | F1 ↑ | MAE ↓ | Corr ↑ |
|:--|:--|--:|--:|--:|--:|--:|--:|
| MOSI | [DREAM-MOSI-s1111.safetensors](https://drive.google.com/file/d/1h3u9TwSVvUlUg8w533rvDor8TwNDoWa8/view?usp=sharing) | 43 | 446.6 MB | 74.48 | 74.34 | 1.005 | 0.560 |
| MOSEI | [DREAM-MOSEI-s1111.safetensors](https://drive.google.com/file/d/1Mcpd9f_-jFWyDOpSXyD-hNSJQH3adtXK/view?usp=sharing) | 10 | 446.6 MB | 78.72 | 78.08 | 0.645 | 0.620 |
| CH-SIMS | [DREAM-CH-SIMS-s1111.safetensors](https://drive.google.com/file/d/1REcDfEHwijsUKxmGmrStIwx5JiRv_0qI/view?usp=sharing) | 43 | 418.1 MB | 76.10 | 75.82 | 0.451 | 0.537 |

The [manifest](checkpoints.json) records byte counts, tensor counts and SHA-256 hashes. Use `sha256` for the downloaded Safetensors file. The separate `source_sha256` identifies the original training checkpoint before export.

For command-line downloads, install the optional [gdown](https://github.com/wkentaro/gdown) dependency. Replace `mosi` with `mosei`, `ch_sims` or `all` as needed.

```bash
python -m pip install gdown==5.2.0
python scripts/download.py mosi
```

To verify a file downloaded by hand, run `python scripts/download.py mosi --verify-only`. This check is offline and never overwrites an existing file.

## Quick evaluation

Each command uses a fresh output directory. Run only the command for the dataset you downloaded.

```bash
python run.py --phase evaluate --config configs/mosi.json --checkpoint weights/DREAM-MOSI-s1111.safetensors --run-dir runs/mosi-1111
python run.py --phase evaluate --config configs/mosei.json --checkpoint weights/DREAM-MOSEI-s1111.safetensors --run-dir runs/mosei-1111
python run.py --phase evaluate --config configs/ch_sims.json --checkpoint weights/DREAM-CH-SIMS-s1111.safetensors --run-dir runs/ch_sims-1111
```

The evaluator writes per-rate scores and their mean to `summary.json`. For a quick smoke test, append `--rates 0.0 0.5 0.9` and use a separate output directory. For MOSEI, the evaluator adds the frozen validation-selected offset **+0.05** before scoring and also saves uncalibrated scores. Do not add it again.

Check a full ten-rate run against the [seed 1111 reference](results/seed1111.json).

```bash
python scripts/verify.py runs/mosi-1111/summary.json
```

See the [evaluation conventions and numerical tolerance](REPRODUCING.md#numerical-verification) for differences at rounding boundaries.

## Training and ablations

Training requires the original pretrained BERT directories. Follow the [training setup](REPRODUCING.md#training-setup) first. Then run one dataset at a time.

```bash
python scripts/reproduce.py mosi
python scripts/reproduce.py mosei
python scripts/reproduce.py ch_sims
```

Each command runs a preflight check, training and evaluation for all three seeds, then writes `runs/<dataset>/main/aggregate.json`. Add `--dry-run` to inspect the commands without loading any data. For a component control, use `python scripts/reproduce.py mosi --variant no_assignment`. See [all available variants](experiments/ablation/configs.json) and the [protocol](REPRODUCING.md).

This repository implements the main DREAM models and selected ablations. The [project page](https://oosyh.github.io/DREAM/#benchmarks) also reports the paper’s additional ASR, raw-signal and DREAM-Lite experiments. Those variants have separate experimental settings and are outside this checkpoint release.

## Citation

```bibtex
@inproceedings{shi2027beyond,
  title     = {Beyond Summaries: Learning to Read Local Evidence for Incomplete Multimodal Sentiment Analysis},
  author    = {Shi, Yuhao and Zhao, Shengjie and Zhong, Hang and Wang, Yu},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=xxeuDaxOaS}
}
```

## License and acknowledgments

The original code is available under the [MIT license](LICENSE). We thank the authors of [MMSA](https://github.com/thuiar/MMSA) and [MIDAS](https://github.com/ultramarineX/MIDAS) for the benchmark features and evaluation protocol. See [NOTICE.md](NOTICE.md) for model, data, figure and font attribution.
