# Attribution and scope

## Code

The original DREAM code in this repository is distributed under the [MIT license](LICENSE). The data reader, missingness schedules and scoring functions implement the evaluation conventions used in the paper. The repository does not bundle a copy of the [MIDAS](https://github.com/ultramarineX/MIDAS) or [MMSA](https://github.com/thuiar/MMSA) codebase. Third-party packages installed as dependencies retain their own licenses.

## Checkpoints

DREAM builds on [BERT](https://github.com/google-research/bert) by Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova. The pretrained encoders are [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) for MOSI and MOSEI and [bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) for CH-SIMS.

The BERT weights are distributed under the [Apache License 2.0](licenses/Apache-2.0.txt). The DREAM checkpoints include **modified, fine-tuned encoder parameters** and trained DREAM modules for multimodal sentiment prediction. We converted the selected model state dictionaries to Safetensors without changing tensor values. The original BERT attribution and license apply to the BERT components. Keep the notice and license with redistributed copies.

## Benchmarks and publication materials

The feature files, full transcripts, labels and raw recordings for MOSI, MOSEI and CH-SIMS are distributed separately by their respective providers. Follow the access and usage terms of each dataset. [MMSA](https://github.com/thuiar/MMSA#2-datasets) documents the feature packages and checksums.

The diagram in the [README](README.md) and the short examples and benchmark results on the [project page](https://oosyh.github.io/DREAM/) accompany the [DREAM paper](https://openreview.net/forum?id=xxeuDaxOaS). The paper gives the original citations for the datasets and comparison methods. The software license does not grant rights over third-party datasets or paper illustrations. Decorative waveforms on the project page are illustrative. The interactive examples use predictions from the released MOSI model for three excerpts discussed in the paper. The audio and vision bars show relative evidence scores at the finest scale. No raw audio, video or feature vectors are included.

## Typefaces

Inter and Source Serif 4 are bundled for offline display under the SIL Open Font License 1.1. See the [Inter license](docs/assets/fonts/inter-OFL.txt) and [Source Serif 4 license](docs/assets/fonts/source-serif-4-OFL.txt).
