<div align="center">

# 🌙 DREAM

**[Beyond Summaries: Learning to Read Local Evidence for Incomplete Multimodal Sentiment Analysis](https://openreview.net/forum?id=xxeuDaxOaS)**

Yuhao Shi · Hang Zhong · Yu Wang · Shengjie Zhao

**ICLR 2027**

[📄 Paper](https://openreview.net/pdf?id=xxeuDaxOaS) &nbsp;·&nbsp; [🌐 Project page](https://oosyh.github.io/DREAM/) &nbsp;·&nbsp; [🎮 Interactive demo](https://oosyh.github.io/DREAM/#examples) &nbsp;·&nbsp; [📦 Checkpoints](https://drive.google.com/drive/folders/1ARsOLpGLujCNA5h2R0pui4McoEycJvov) &nbsp;·&nbsp; [📖 BibTeX](docs/assets/dream.bib)

</div>

**What happens when a single word goes missing?** DREAM learns which local cues in text, audio and video matter most for sentiment prediction. [Try masking words](https://oosyh.github.io/DREAM/#examples) to see how a prediction changes.

![DREAM learns the value of local evidence and uses it to exchange information across modalities.](docs/assets/framework.png)

## ⚡ Quick start

From a fresh Python 3.11 environment, install PyTorch and the dependencies.

```bash
git clone https://github.com/oosyh/DREAM.git
cd DREAM
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

### 1. Get the data

Choose one dataset and place its **unaligned** [MMSA features](https://github.com/thuiar/MMSA#2-datasets) at the path below. Each DREAM checkpoint includes the fine-tuned BERT encoder.

| Dataset | `--dataset` | Feature file | DREAM weights |
| :-- | :-- | :-- | :-- |
| MOSI | `mosi` | `data/mosi/unaligned_50.pkl` | [Download · 447 MB](https://drive.google.com/file/d/1h3u9TwSVvUlUg8w533rvDor8TwNDoWa8/view?usp=sharing) |
| MOSEI | `mosei` | `data/mosei/unaligned_50.pkl` | [Download · 447 MB](https://drive.google.com/file/d/1Mcpd9f_-jFWyDOpSXyD-hNSJQH3adtXK/view?usp=sharing) |
| CH-SIMS | `ch_sims` | `data/sims/unaligned_39.pkl` | [Download · 418 MB](https://drive.google.com/file/d/1REcDfEHwijsUKxmGmrStIwx5JiRv_0qI/view?usp=sharing) |

### 2. Evaluate a checkpoint

```bash
python scripts/download.py mosi
python run.py --dataset mosi --phase evaluate
```

The first command downloads and verifies the weights. The second saves scores for all ten missing rates and their mean to `runs/mosi/dream/eval/summary.json`. Replace `mosi` in both commands to switch datasets.

For CPU evaluation, change `cu121` to `cpu` during installation and add `--device cpu` to the evaluation command. See the [reproduction guide](REPRODUCING.md) for custom paths and reference scores.

## 🚀 Train DREAM or DREAM-Lite

[Prepare the pretrained BERT encoder](REPRODUCING.md#training) and choose one command. Each run trains once, selects a checkpoint on the validation set and evaluates it on the test set.

```bash
python run.py --dataset mosi --phase train
python run.py --dataset mosi --phase train --model lite
```

**DREAM-Lite** uses dilated depthwise convolutions for audio and video in place of the two BiGRUs. We provide the Lite training and evaluation code. The downloadable checkpoints are for DREAM.

## 📖 Citation

```bibtex
@inproceedings{shi2027beyond,
  title     = {Beyond Summaries: Learning to Read Local Evidence for Incomplete Multimodal Sentiment Analysis},
  author    = {Shi, Yuhao and Zhong, Hang and Wang, Yu and Zhao, Shengjie},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=xxeuDaxOaS}
}
```

Thanks to [MMSA](https://github.com/thuiar/MMSA) for the features and [MIDAS](https://github.com/ultramarineX/MIDAS) for the evaluation protocol. The code is available under the [MIT license](LICENSE). See [NOTICE.md](NOTICE.md) for third-party credits.
