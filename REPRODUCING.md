# Reproducing DREAM

Start with [installation and dataset access](README.md#setup). The repository supports three levels of reproduction.

| Goal | Inputs | Command for MOSI |
|:--|:--|:--|
| Check the published aggregates | Files in this repository, Python standard library | `python scripts/check_results.py` |
| Evaluate a paper checkpoint | Processed features and one released Safetensors file | [Quick evaluation](README.md#quick-evaluation) |
| Retrain all three seeds | Processed features and a local pretrained BERT model | `python scripts/reproduce.py mosi` |

## Feature format

Use the original unaligned feature bundles from [MMSA](https://github.com/thuiar/MMSA#2-datasets). Keep each split in its supplied order. Mask generation depends on that order. The default layout is

```text
data/
  mosi/unaligned_50.pkl
  mosei/unaligned_50.pkl
  sims/unaligned_39.pkl
pretrained/
  bert-base-uncased/
  bert-base-chinese/
weights/
  DREAM-MOSI-s1111.safetensors
  DREAM-MOSEI-s1111.safetensors
  DREAM-CH-SIMS-s1111.safetensors
```

Each pickle holds `train`, `valid` and `test` dictionaries. Standalone evaluation uses the test split. The loader reads `id`, `regression_labels`, `text_bert`, `audio`, `vision`, `audio_lengths` and `vision_lengths`. Text has shape `[N, 3, tokens]` with token IDs, attention mask and token types. Audio and vision each have shape `[N, frames, channels]` and keep their own time axes.

| Configuration | Audio channels | Visual channels | Epochs | Learning rate outside BERT | Selection criterion |
|:--|--:|--:|--:|--:|:--|
| [MOSI](configs/mosi.json) | 5 | 20 | 100 | 0.002 | Validation MSE-based loss |
| [MOSEI](configs/mosei.json) | 74 | 35 | 20 | 0.0015 | Validation MSE-based loss |
| [CH-SIMS](configs/ch_sims.json) | 33 | 709 | 100 | 0.002 | Validation MAE |

The CH-SIMS model uses a [fixed visual normalization vector](configs/assets/ch_sims_vision_rms.json) computed on the training split. The loader converts features to FP32, replaces negative infinity in audio with zero, and preserves the original padding masks. Missing text tokens become `[UNK]`. Audio and visual frames that are missing become zero vectors. No additional alignment or feature standardization is required.

## Training setup

Use the local PyTorch versions of [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased) for MOSI and MOSEI and [BERT base Chinese](https://huggingface.co/google-bert/bert-base-chinese) for CH-SIMS. Save the configuration and weights together. For example, to fetch only the English encoder before training, run the following command while online.

```bash
python -c "from huggingface_hub import snapshot_download as fetch; fetch('google-bert/bert-base-uncased', allow_patterns=['config.json','model.safetensors'], local_dir='pretrained/bert-base-uncased')"
```

For CH-SIMS, replace both occurrences of `bert-base-uncased` with `bert-base-chinese`. Training loads the encoder locally. A downloaded DREAM checkpoint already contains the encoder and can be evaluated offline.

The recorded training setup used FP32, batch size 32, Adam and a BERT learning rate of 0.00001. The schedule starts with linear warm-up and then decays by cosine. The fixed model uses three scales with text windows of 3, 7 and 15 and audio and vision windows of 15, 35 and 75. Inspect all defaults with `python run.py --phase show-config --config configs/mosi.json`.

### Run one seed

Each phase uses the same configuration and run directory. Preserve the same path overrides across phases when using `--data-path` and `--bert-path`.

```bash
python run.py --config configs/mosi.json --seed 1111 --run-dir runs/one-mosi --phase preflight
python run.py --config configs/mosi.json --seed 1111 --run-dir runs/one-mosi --phase train
python run.py --config configs/mosi.json --seed 1111 --run-dir runs/one-mosi --phase test
```

1. **Preflight** checks the configuration, runs one training batch with backward propagation and evaluates validation data. It performs no optimizer updates.
2. **Train** writes the resolved configuration, epoch history, selection summary and `best.safetensors`. After an interruption, add `--resume` to the training command if `last_resume.pt` exists. Use only snapshots created by your own trusted runs. The configurations save resume state every ten epochs on MOSI and every epoch on CH-SIMS. MOSEI has this feature disabled by default.
3. **Test** rechecks the selected epoch, checkpoint hash and validation results before scoring the ten test masks. The output is `test/summary.json`. Use a new output directory for another evaluation.

### Selection and aggregation

Training draws a rate separately for each sample and modality and leaves half of the samples in each stream unmasked. The initial upper bound is 0.9. Subsequent draws extend to 1.0 on MOSI and stay at 0.9 on MOSEI and CH-SIMS. The single-worker loader refreshes its masks when index zero is sampled. For validation and testing, the mask generator resets to the run seed for every modality and rate. This makes the masks nested across rates.

For each seed, select the first strict minimum of the validation criterion at 50% missingness after epoch 1. One checkpoint supplies every test metric at all ten rates. Average the ten scores within each seed, then compute the mean and sample standard deviation across seeds 1111, 1112 and 1113. The supplied runner writes the combined result automatically. To aggregate existing runs, use

```bash
python scripts/summarize.py runs/mosi/main/1111/test/summary.json runs/mosi/main/1112/test/summary.json runs/mosi/main/1113/test/summary.json --output runs/mosi/main/aggregate.json
```

### MOSEI calibration

MOSEI uses a common additive offset of **+0.05** for every seed and missing rate. The offset was chosen using only validation predictions at 50% missingness, after checkpoint selection. Across the three seeds, eligible offsets allow at most a 0.005 increase in MAE and at most a 0.002 decrease in either Acc-2⁻ or F1⁺ relative to zero offset. Of the eligible candidates, +0.05 has the highest mean Acc-2⁺.

Run `python scripts/check_calibration.py` to replay this decision from the [nine validation aggregates](configs/assets/mosei_calibration.json). Both `test` and `evaluate` apply the offset and retain the original scores under `uncalibrated`. The optional `--save-predictions` flag on `evaluate` writes **raw** predictions, labels, IDs and the offset to local NPZ files. Apply the offset once when rescoring these raw predictions. Keep these files private under the dataset terms.

### Metrics

- **MOSI and MOSEI** use two binary conventions. The ⁻ variant ignores neutral targets and uses a strict positive threshold. The ⁺ variant keeps neutral targets and groups zero with the positive class. For Acc-5 and Acc-7, clip to [−2, 2] and [−3, 3] respectively, then round to the nearest integer.
- **CH-SIMS** clips scores to [−1, 1]. Positive scores are strictly greater than zero. Acc-3 uses cut points −0.1 and 0.1. Acc-5 adds −0.7 and 0.7. Each boundary belongs to its lower class.
- **F1** uses the ground-truth class frequencies as weights. **Corr** is Pearson correlation. **MAE** is mean absolute error. Scores are rounded to four decimal places at each rate before averaging. Classification scores in JSON are fractions. Tables show percentages.

## Numerical verification

[Seed-level scores](results/seed_metrics.csv) cover all 90 dataset, seed and missing-rate settings. These are aggregate metrics, with no per-example labels. `python scripts/check_results.py` checks the [seed 1111 reference](results/seed1111.json) and the [project-page CSV](docs/assets/performance.csv), then prints the main results.

Run `python scripts/verify.py runs/mosi-1111/summary.json` after a complete evaluation. The verifier checks the file identity, epoch, offset, test count and all rates. It reports drift above 0.000001. It flags any MAE or Corr deviation over 0.00021, or a classification deviation over `1/N + 0.00011` in fractional units, where `N` is the test split size. This is a practical check for small platform differences. Exact agreement can depend on numerical kernels and threshold rounding.

In a CPU evaluation, a single MOSI prediction at 80% missingness crossed the rounding boundary at 0.5. The archived Acc-5 and Acc-7 were 26.68% and 25.36%. The CPU evaluation gave 26.82% and 25.51%. This affected only these two scores at that rate. The published reference remains unchanged.

## Component controls

Use `python scripts/reproduce.py mosi --variant no_regional_rank` to run the same protocol with one component disabled. The [variant definitions](experiments/ablation/configs.json) override only the specified model fields. The [ablation entry point](experiments/ablation/run.py) also accepts the single-seed commands above with `--variant`.

| Variant | Change |
|:--|:--|
| `no_regional_rank` | Remove supervision of the regional ranking. |
| `no_assignment` | Remove the damage-guided allocation constraint. |
| `single_region` | Disable paired ranking. |
| `no_lifting` | Disable the lifting update. |
| `summary_only` | Read source summaries without local details. |
| `no_q_prior` | Remove the learned value prior from local reading. |
| `uniform_local_compat` | Remove the recipient-dependent compatibility term. |
| `scales_1`, `scales_2`, `scales_4` | Vary the number of scales. |
| `aux_010`, `aux_040`, `intensity_025`, `intensity_100` | Vary the auxiliary or intensity loss coefficient. |

## Offline tests

Run `python -m unittest discover -s tests -v` after installing the dependencies. The suite uses a small encoder and synthetic features. It covers masking, matched deletions, model gradients, prediction without labels, validation selection, interrupted training, score aggregation and checkpoint integrity. No dataset, GPU or downloads are required.
