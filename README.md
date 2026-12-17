<div align="center">

# DREAM

**[Beyond Summaries: Learning to Read Local Evidence for Incomplete Multimodal Sentiment Analysis](https://openreview.net/forum?id=xxeuDaxOaS)**

Yuhao Shi · Shengjie Zhao · Hang Zhong · Yu Wang

**ICLR 2027**

[Paper](https://openreview.net/pdf?id=xxeuDaxOaS) · [Project page](https://oosyh.github.io/DREAM/) · [Checkpoints](#checkpoints) · [Reproduction guide](REPRODUCING.md) · [BibTeX](#citation)

</div>

DREAM predicts sentiment from incomplete text, audio and video. During training, it learns which local cues matter by comparing the loss after removing two equally sized regions. At inference, it uses those cues in a single forward pass.

![DREAM learns the value of local evidence and uses it to exchange information across modalities.](docs/assets/framework.png)

[Explore the results](https://oosyh.github.io/DREAM/#results) · [Try masking words](https://oosyh.github.io/DREAM/#examples)

## Checkpoints

Each [Google Drive checkpoint](https://drive.google.com/drive/folders/1ARsOLpGLujCNA5h2R0pui4McoEycJvov) includes the fine-tuned BERT encoder. The released models use seed 1111. The main paper reports averages over three seeds.

| Dataset | Weights | Configuration | Input features |
| :-- | :-- | :-- | :-- |
| MOSI | [Safetensors · 447 MB](https://drive.google.com/file/d/1h3u9TwSVvUlUg8w533rvDor8TwNDoWa8/view?usp=sharing) | [mosi.json](configs/mosi.json) | `data/mosi/unaligned_50.pkl` |
| MOSEI | [Safetensors · 447 MB](https://drive.google.com/file/d/1Mcpd9f_-jFWyDOpSXyD-hNSJQH3adtXK/view?usp=sharing) | [mosei.json](configs/mosei.json) | `data/mosei/unaligned_50.pkl` |
| CH-SIMS | [Safetensors · 418 MB](https://drive.google.com/file/d/1REcDfEHwijsUKxmGmrStIwx5JiRv_0qI/view?usp=sharing) | [ch_sims.json](configs/ch_sims.json) | `data/sims/unaligned_39.pkl` |

## Setup

Use a fresh Python 3.11 environment. These commands install PyTorch with CUDA 12.1.

```bash
git clone https://github.com/oosyh/DREAM.git
cd DREAM
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Download the **unaligned** features from [MMSA](https://github.com/thuiar/MMSA#2-datasets) and place the file at the path above, or pass `--data-path`. Only load trusted pickle files.

## Quick evaluation

The example below downloads the MOSI checkpoint into `weights/` and evaluates it at ten missing rates.

```bash
python -m pip install gdown==5.2.0
python scripts/download.py mosi
python run.py --phase evaluate --config configs/mosi.json \
  --checkpoint weights/DREAM-MOSI-s1111.safetensors --run-dir runs/mosi-1111
```

Scores for each missing rate and their mean are saved in `runs/mosi-1111/summary.json`. For CPU evaluation, replace `cu121` with `cpu` during setup and add `--device cpu` to the last command.

[Commands for all datasets and reference scores](REPRODUCING.md#checkpoint-evaluation)

## Training

After [setting up the pretrained encoder](REPRODUCING.md#training-setup), run the three-seed experiment for your dataset.

```bash
python scripts/reproduce.py mosi
```

Use `mosei` or `ch_sims` for the other datasets. See the [reproduction guide](REPRODUCING.md) for single-seed training, evaluation settings and ablations.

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

## Acknowledgments and license

We thank [MMSA](https://github.com/thuiar/MMSA) for the benchmark features and [MIDAS](https://github.com/ultramarineX/MIDAS) for the evaluation protocol. DREAM code is released under the [MIT license](LICENSE). See [NOTICE.md](NOTICE.md) for third-party licenses and attribution.
