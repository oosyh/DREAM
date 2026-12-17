# Reproducing DREAM

Run commands from the repository root after [installation](README.md). The examples use MOSI. The same commands accept `mosei` and `ch_sims`.

## Data

Download the **unaligned** feature bundle from [MMSA](https://github.com/thuiar/MMSA#2-datasets). Check the archive against the provider’s checksum and only open trusted pickle files. Keep the original split order so the evaluation masks match.

| Config | File in the MMSA package | Default local path | Test samples |
| :-- | :-- | :-- | --: |
| [MOSI](configs/mosi.json) | `MOSI/Processed/unaligned_50.pkl` | `data/mosi/unaligned_50.pkl` | 686 |
| [MOSEI](configs/mosei.json) | `MOSEI/Processed/unaligned_50.pkl` | `data/mosei/unaligned_50.pkl` | 4,659 |
| [CH-SIMS](configs/ch_sims.json) | `SIMS/Processed/unaligned_39.pkl` | `data/sims/unaligned_39.pkl` | 457 |

Each pickle contains `train`, `valid` and `test` splits. The [loader](src/data.py) reads `id`, `regression_labels`, `text_bert`, `audio`, `vision`, `audio_lengths` and `vision_lengths`. CH-SIMS uses the supplied [training-set normalization vector](configs/assets/ch_sims_vision_rms.json).

## Checkpoint evaluation

```bash
python scripts/download.py mosi
python run.py --dataset mosi --phase evaluate
python scripts/verify.py runs/mosi/dream/eval/summary.json
```

The downloader checks the file size and SHA-256 against [checkpoints.json](checkpoints.json). If you downloaded a file manually, keep its original name in `weights/` and run `python scripts/download.py mosi --verify-only`. You can evaluate offline without downloading BERT separately.

To use your own paths or check just three missing rates on a CPU, run

```bash
python run.py --dataset mosi --phase evaluate --device cpu \
  --data-path data/mosi/unaligned_50.pkl \
  --checkpoint weights/DREAM-MOSI-s1111.safetensors \
  --rates 0.0 0.5 0.9 --run-dir runs/mosi-preview
```

Use an empty `--run-dir` for each new evaluation. Read `by_rate` in `summary.json` for individual scores and `test_mean` for their mean. `--save-predictions` also writes local arrays of predictions, IDs and labels.

### Reference scores

These scores are for the released DREAM checkpoints (seed 1111), averaged over missing rates from 0% to 90% in 10-point increments. Acc-2 and F1 are percentages. Both exclude neutral targets on MOSI and MOSEI.

| Dataset | Epoch | Acc-2 ↑ | F1 ↑ | MAE ↓ | Corr ↑ |
| :-- | --: | --: | --: | --: | --: |
| MOSI | 43 | 74.48 | 74.34 | 1.005 | 0.560 |
| MOSEI | 10 | 78.72 | 78.08 | 0.645 | 0.620 |
| CH-SIMS | 43 | 76.10 | 75.82 | 0.451 | 0.537 |

The [verifier](scripts/verify.py) checks all ten rates against the [archived scores](results/seed1111.json) for the released files. Small numerical differences can change a rounded decision. In our CPU check, one MOSI prediction at 80% missingness crossed a rounding threshold. Acc-5 was 26.82% versus 26.68% in the archive and Acc-7 was 25.51% versus 25.36%. The verifier displays such differences and fails for deviations above `1/N + 0.00011` in classification fractions or `0.00021` in MAE and Corr, where `N` is the test size.

## Training

Use [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased) for MOSI and MOSEI or [BERT base Chinese](https://huggingface.co/google-bert/bert-base-chinese) for CH-SIMS. To fetch the English encoder, run

```bash
python -c "from huggingface_hub import snapshot_download as fetch; fetch('google-bert/bert-base-uncased', allow_patterns=['config.json','model.safetensors'], local_dir='pretrained/bert-base-uncased')"
```

For CH-SIMS, replace both instances of `bert-base-uncased` with `bert-base-chinese`. You can also pass `--bert-path` to a local directory containing the weights and configuration.

| Model | Run command | Output directory |
| :-- | :-- | :-- |
| DREAM | `python run.py --dataset mosi --phase train` | `runs/mosi/dream/train/` |
| DREAM-Lite | `python run.py --dataset mosi --phase train --model lite` | `runs/mosi/lite/train/` |

The training command checks one batch, trains the model, then tests `best.safetensors`. It saves the scores in `test/summary.json` under the output directory. To evaluate a trained Lite model separately, use `python run.py --dataset mosi --model lite --phase evaluate`. This reads the Lite training output by default. Use `--checkpoint` for a different file.

### Settings

- Both models use FP32, batch size 32 and Adam. BERT starts with a base learning rate of 0.00001. Other layers use 0.002 on MOSI and CH-SIMS and 0.0015 on MOSEI.
- Training runs for 100 epochs on MOSI and CH-SIMS and 20 on MOSEI. After epoch 1, the earliest minimum validation loss at 50% missingness selects a single checkpoint. The criterion is MSE-based loss for MOSI and MOSEI and MAE for CH-SIMS.
- On MOSEI, DREAM adds a fixed **+0.05** offset chosen on validation data before scoring. The evaluator also reports uncalibrated results. DREAM-Lite uses raw scores on every dataset.
- Missing text tokens become `[UNK]`. Missing audio and visual frames become zero vectors. The [metrics](src/metrics.py) use weighted F1 and Pearson correlation. Classification values in JSON are fractions.

Run `python -m unittest discover -s tests -v` to check the implementation offline with synthetic inputs.
