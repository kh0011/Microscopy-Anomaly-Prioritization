# Training settings and replicate results

The [README](README.md) describes the data splits, readouts and ranking rules. This archive records the study settings and evaluation results. The repository provides patch readouts only for the jointly trained FBES-MAE models with seed `2026`. It contains no training scripts or trained weights.

## 1. Training Hyperparameters and Model Selection

All runs, including both stages of staged FBES-MAE, used Adam with a learning rate of `0.001` and a batch size of `16`. Epoch numbers start at 1. The primary FBES-MAE model for each dataset was trained jointly with seed `2026`.

| Model or stage | Training seeds | Epochs run (C16 / TCT) | C16 epoch used | TCT epoch used |
| :--- | :--- | :---: | ---: | ---: |
| FBES-MAE, joint | 2026, 2027, 2028 | 3 / 15 | 3 | 15 |
| FBES-MAE, staged (Stage 1) | 2026, 2027, 2028 | 15 / 15 | 15 | 15 |
| FBES-MAE, staged (Stage 2) | 2026, 2027, 2028 | 15 / 15 | 15 | 15 |
| AE | 2026 | 15 / 15 | 11 | 14 |
| MemAE | 2026 | 15 / 15 | 15 | 15 |
| No-FBES control | 2026 | 3 / 15 | 3 | 14 |

**Data separation.** Internal holdout patches came from the fitting split and were excluded from parameter updates. Their coordinates were distinct from training coordinates, although source images could overlap. The labeled validation set used to select scoring rules was separate from the entire fitting split by whole-slide image (WSI) on CAMELYON16 (C16) and by patient on HMCHH-TCT-CellDet (TCT).

- **Joint FBES-MAE.** On C16, preliminary rankings by normalized error (N) on the labeled validation set informed the fixed three-epoch schedule. On TCT, the primary run evaluated mean negative log-likelihood (NLL) on the internal holdout after each epoch using the four fixed masks. Epoch 15 had the lowest mean NLL. Seeds `2027` and `2028` reused the primary epoch for each dataset.
- **Staged FBES-MAE.** Stage 1 minimized mean squared error for 15 epochs. Stage 2 froze the shared network and mean output layer at their Stage 1 values and trained only the variance head under NLL. After each of the 15 epochs, the four fixed masks were used to compute mean internal holdout NLL. The epoch with the lowest mean NLL was selected, with ties going to the earlier epoch. All six runs selected epoch 15.
- **AE and MemAE.** The convolutional autoencoder (AE) and memory-augmented autoencoder (MemAE) each trained for 15 epochs. Each used the epoch with the lowest mean internal holdout NLL.
- **No-FBES control.** The weights and bias of the frequency-band energy summary (FBES) projection were set to zero and frozen. Each control was retrained once on the primary model's training patches. C16 used the fixed three-epoch schedule. On TCT, epoch 14 had the lowest mean internal holdout NLL over 15 epochs.

During FBES-MAE training, 16 of the 64 block locations were randomly selected as visible. At inference, four fixed masks made each block visible once and a target three times. See Appendix A.2 of the paper for the network layers and masks, [models/](models/) for the FBES-MAE implementation, [masking.py](models/masking.py) for the masks and [inference.py](inference.py) for the four passes.

## 2. Three-Seed Replicate Differences for Jointly Trained FBES-MAE (Seeds 2026, 2027, 2028)

Each row reports the difference in pooled R10 (composite minus reference) in percentage points (pp). Scoring rules were selected separately for each seed on the labeled validation set. On TCT with seed `2028`, EV reduced to E alone.

| Dataset | Comparison (Composite−Ref.) | 2026 | 2027 | 2028 | Three-Seed Mean [95% CI] |
| :--- | :--- | ---: | ---: | ---: | ---: |
| C16 | EV−E | +17.99 | +18.95 | +17.40 | +18.11 [+10.94, +37.61] |
| C16 | EV−V | +14.27 | +15.36 | +14.48 | +14.70 [+8.71, +30.12] |
| C16 | EN−E | +12.99 | +8.65 | +8.42 | +10.02 [+4.52, +22.64] |
| C16 | EN−N | +4.24 | +5.38 | +3.87 | +4.50 [+1.48, +11.64] |
| C16 | VN−V | +11.18 | +12.99 | +10.42 | +11.53 [+6.43, +24.42] |
| C16 | VN−N | +6.16 | +13.31 | +8.79 | +9.42 [+3.97, +21.69] |
| TCT | EV−E | +1.47 | +1.48 | +0.00 | +0.98 [+0.39, +1.50] |
| TCT | EV−V | +4.91 | +5.92 | +2.61 | +4.48 [+2.93, +5.77] |
| TCT | EN−E | +1.45 | +1.65 | +1.34 | +1.48 [+0.67, +2.21] |
| TCT | EN−N | +0.57 | +1.46 | +0.42 | +0.82 [−0.19, +2.14] |
| TCT | VN−V | +4.48 | +5.86 | +3.96 | +4.77 [+3.13, +6.13] |
| TCT | VN−N | +0.16 | +1.22 | +0.44 | +0.61 [−0.46, +1.98] |

**Reading the tables.** R10 is the fraction of all positive patches retrieved at a 10% budget per image. Differences use unrounded values. Each three-seed mean averages the three unrounded differences. E denotes prediction error, V predictive variance and N the ratio of patch means E/V. EV, EN and VN combine the two named terms after within-image standardization. See [Readouts and scores](README.md#readouts-and-scores) for definitions and Appendix A.3 for the selection grid and tie rules.

**Paired bootstrap for both three-seed tables.** Each of 5,000 resamples (seed `20261212`) drew 71 WSIs on C16 or 89 patients on TCT uniformly with replacement, keeping each patient's tiles together. Within each comparison, methods and seeds shared the same draw. Pooled hit counts and positive-patch totals included each unit as many times as it was drawn.

The three seed-specific paired differences were averaged within each resample. The 2.5th and 97.5th percentiles of these means give the pointwise 95% confidence intervals (CIs). The intervals capture evaluation-cohort sampling variation only. Fitted models and scoring rules remained fixed throughout resampling.

## 3. Per-Seed Differences Between Joint and Staged FBES-MAE Training (Seeds 2026, 2027, 2028)

These results accompany Table 4 of the paper. Each entry gives pooled R10 for joint training minus pooled R10 for staged training (pp). For each seed, the two training schemes selected signs and weights independently on the corresponding labeled validation set. Staged E uses the Stage 1 mean predictions.

| Dataset | Score (Joint−Staged) | 2026 | 2027 | 2028 | Three-Seed Mean [95% CI] |
| :--- | :--- | ---: | ---: | ---: | ---: |
| C16 | E | −1.21 | −1.29 | −1.29 | −1.26 [−2.56, −0.22] |
| C16 | V | −2.28 | −5.03 | −6.01 | −4.44 [−11.12, −1.36] |
| C16 | N | +7.41 | −0.28 | +3.32 | +3.48 [+1.26, +8.14] |
| C16 | EV | +4.31 | +0.24 | +1.85 | +2.13 [+0.48, +5.36] |
| C16 | EN | +7.47 | −1.21 | +2.14 | +2.80 [+0.20, +7.71] |
| C16 | VN | +2.74 | −1.34 | −1.64 | −0.08 [−2.69, +2.10] |
| TCT | E | +2.02 | +1.74 | −0.52 | +1.08 [+0.05, +2.39] |
| TCT | V | +5.15 | +2.61 | +4.86 | +4.21 [+2.72, +5.58] |
| TCT | N | +5.54 | +6.49 | +2.67 | +4.90 [+3.34, +6.90] |
| TCT | EV | +3.29 | +3.22 | −0.52 | +2.00 [+1.07, +3.15] |
| TCT | EN | +3.23 | +4.04 | +0.82 | +2.69 [+1.77, +3.80] |
| TCT | VN | +2.95 | +3.47 | +1.05 | +2.49 [+1.30, +4.02] |

Pointwise 95% CIs for the three-seed means use the paired procedure above with 5,000 resamples (seed `20261212`), by WSI on C16 and by patient on TCT.

## 4. Primary-Model Positive-Patch Hits Across Four Review Budgets (5%, 10%, 20%, 30%)

These are the raw positive-patch counts underlying Figure 3E,F of the paper. The 10% rows correspond to Table 2. Each dataset used the same primary-model predictions (seed `2026`) and frozen validation-selected scoring configurations at all four budgets.

| Dataset | Review Budget (%) | Prediction Error (E) | Predictive Variance (V) | Normalized Error (N) | Error and Variance (EV) | Error and Normalized Error (EN) | Variance and Normalized Error (VN) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C16 | 5 | 1,637 | 2,545 | 4,625 | 9,460 | 6,498 | 8,076 |
| C16 | 10 | 4,461 | 7,027 | 10,485 | 16,852 | 13,408 | 14,727 |
| C16 | 20 | 11,385 | 17,173 | 20,794 | 27,275 | 23,552 | 24,649 |
| C16 | 30 | 19,350 | 27,530 | 29,726 | 35,034 | 31,648 | 32,303 |
| TCT | 5 | 1,396 | 1,221 | 1,489 | 1,474 | 1,493 | 1,451 |
| TCT | 10 | 2,538 | 2,198 | 2,625 | 2,683 | 2,681 | 2,641 |
| TCT | 20 | 4,337 | 3,769 | 4,288 | 4,476 | 4,519 | 4,443 |
| TCT | 30 | 5,843 | 5,315 | 5,748 | 6,004 | 6,022 | 5,999 |

The budget was rounded down to a whole number of patches separately for each WSI or tile. Ties were resolved by ascending `y`, then ascending `x`. For a TCT tile with 64 candidates, the four budgets allowed 3, 6, 12 and 19 patches, respectively. Divide hits by 68,870 positive patches on C16 or 9,884 on TCT to obtain pooled recall. Evaluation covered 71 WSIs on C16 and 5,032 tiles from 89 patients on TCT.

## 5. Complete Within-Model Paired Differences for the No-FBES Control (Seed 2026)

These results accompany Table 5 of the paper. Each dataset had one retrained control (seed `2026`). The comparisons are descriptive, with no additional hypothesis tests or adjusted p values.

### Validation-selected rules for the two controls

Each control selected directions, signs and weights independently on its labeled validation set using the grid and tie rules in Appendix A.3. ↑ ranks high values first and ↓ ranks low values first. In the composite columns, $z_j$ denotes standardization across candidate patches in image $j$.

| Dataset | E | V | N | EV | EN | VN |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| C16 | ↑ | ↑ | ↓ | $-0.50\,z_j(E) + 0.50\,z_j(V)$ | $+0.33\,z_j(E) - 0.67\,z_j(N)$ | $+0.50\,z_j(V) - 0.50\,z_j(N)$ |
| TCT | ↑ | ↑ | ↑ | $+0.66\,z_j(E) + 0.34\,z_j(V)$ | $+0.80\,z_j(E) - 0.20\,z_j(N)$ | $+0.66\,z_j(V) + 0.34\,z_j(N)$ |

### R10 (%) and mean within-image AUROC

The six score columns report R10 in percent. Only EV has a separate mean within-image AUROC column.

| Dataset | Model Variant | E | V | N | EV | EV Mean Within-Image AUROC | EN | VN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C16 | Primary | 6.48 | 10.20 | 15.22 | 24.47 | 0.7567 | 19.47 | 21.38 |
| C16 | No-FBES control | 6.30 | 9.61 | 12.21 | 24.77 | 0.7729 | 18.39 | 23.08 |
| TCT | Primary | 25.68 | 22.24 | 26.56 | 27.14 | 0.7184 | 27.12 | 26.72 |
| TCT | No-FBES control | 25.83 | 24.65 | 21.83 | 26.20 | 0.7193 | 25.96 | 26.10 |

### Paired R10 differences within each model (pp)

Each difference compares a composite with the indicated direct term within the same model. The calculation uses unrounded R10 values.

| Dataset | Model Variant | EV−E [95% CI] | EV−V [95% CI] | EN−E [95% CI] | VN−V [95% CI] |
| :--- | :--- | ---: | ---: | ---: | ---: |
| C16 | Primary | +17.99 [10.69, 38.62] | +14.27 [8.39, 30.25] | +12.99 [5.40, 30.61] | +11.18 [5.48, 24.76] |
| C16 | No-FBES control | +18.47 [11.26, 38.56] | +15.16 [9.19, 31.21] | +12.09 [5.54, 25.90] | +13.47 [8.09, 27.79] |
| TCT | Primary | +1.47 [0.43, 2.28] | +4.91 [2.89, 6.53] | +1.45 [0.38, 2.33] | +4.48 [2.99, 5.73] |
| TCT | No-FBES control | +0.37 [−0.04, +0.91] | +1.56 [0.55, 2.39] | +0.13 [−0.22, +0.59] | +1.46 [0.50, 2.22] |

Pointwise 95% CIs use the 2.5th and 97.5th percentiles of 2,000 paired bootstrap resamples (seed `20261215`) by WSI on C16 or patient on TCT. Each draw kept all tiles from a patient together. The intervals reflect evaluation-cohort sampling variation only, with the fitted models and validation-selected rules held fixed.
