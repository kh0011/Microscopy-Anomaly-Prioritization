# Budgeted Anomaly Prioritization in Microscopy by Contrasting Prediction Error and Predictive Variance

Which patches would you review first if you could inspect only a fraction of each image? This repository lets you compare ranking rules on the same model predictions, without downloading whole-slide images or training a network.

- [Readouts](readouts/) contain patch-level measurements from the primary jointly trained FBES-MAE model for each dataset, patch labels and evaluation patch–region links.
- The [data directory](data/) contains the study splits and patch coordinates for CAMELYON16 (C16) and HMCHH-TCT-CellDet (TCT).
- [Scoring](scoring.py) provides within-image scoring and ranking. [Models](models/) and [inference](inference.py) provide FBES-MAE and four-pass readout extraction.

**No trained weights, raw images or original annotation files are included.** The readouts are patch averages, not pixel-level prediction maps. Use your own trained parameters to process new images. This is a research resource, not a diagnostic tool.

## Try a ranking rule on validation data

Run from the repository root with Python 3.11. Readout analysis needs no PyTorch installation or GPU.

```bash
python -m pip install -r requirements.txt
```

The example ranks one complete validation tile using the EV rule selected on the full TCT validation set (Table 2). These settings are specific to this model and dataset. The scorer accepts only the seven columns in `FEATURES`, not labels or patient identifiers.

```python
import pandas as pd
from scoring import FEATURES, ImageScores

validation = pd.read_parquet("readouts/tct/validation.parquet", columns=FEATURES)
_, tile = next(iter(validation.groupby("image_id", sort=False)))
image = ImageScores(tile)
scores = image.composite("EV", weight=0.66, signs=(+1, -1))
positions = image.review(scores, percent=10)
print(tile.iloc[positions][["image_id", "x", "y", "E", "V"]])
```

Try `image.single("N", sign=+1)` or `image.single("WNLL", sign=+1, alpha=0.50)`. For a new rule, pass your own score vector in input row order to `image.order(scores)` or `image.review(scores, percent=10)`. Both return row positions for `.iloc`.

## What was selected where?

The study fitted a separate model for each dataset. Fitting, labeled validation and final evaluation were disjoint by whole-slide image (WSI) on C16 and by patient on TCT. The internal holdout is **part of fitting**, not the labeled validation set.

| Role | C16 | TCT | Use in the study |
| --- | ---: | ---: | --- |
| Fitting: `train.csv` | 28,000 patches | 26,241 patches | Update model parameters. |
| Fitting: `holdout.csv` | 2,000 patches | 1,865 patches | Set aside from parameter updates. Used for epoch selection on TCT. |
| `validation.parquet` | 23 WSIs, 245,734 patches | 1,000 tiles, 15 patients, 64,000 patches | Select scoring directions and weights using validation labels. |
| `evaluation.parquet` | 71 WSIs, 884,079 patches | 5,032 tiles, 89 patients, 322,048 patches | Apply the frozen rules and measure performance. |

**Model selection.** On C16, preliminary rankings by normalized error (N) on the labeled validation set informed the fixed three-epoch schedule. On TCT, epoch 15 had the lowest mean negative log-likelihood (NLL) on the internal holdout. Training and holdout coordinates do not overlap, but their source images can be shared (Sections 2.4 and 2.6.1).

**Score selection.** With predictions fixed, the study chose each rule separately on the corresponding labeled validation set. It maximized pooled positive-patch recall at 10% per image (R10), breaking ties by R20, then R30. Appendix A.3 gives the candidate grids and further tie rules. The same selected directions and weights were then used at every evaluation budget. The scoring module does not select them.

**Final evaluation.** For a new comparison, finish all choices on validation before opening the evaluation outcomes. Rank every image separately using only its readouts and coordinates. Use evaluation labels and region links to measure the resulting lists, not to adjust the rules. The paper identifies the two additional EV-versus-N comparisons as exploratory analyses after inspection of evaluation results (Section 2.6.3), not as score selection.

## Find a patch

Coordinates are zero-based top-left pixels of a 256 × 256 patch. Within each dataset and split, join on **`image_id`, `x`, `y`**. The review unit is a WSI on C16 and a tile on TCT, not a patient.

- **C16:** Fitting used 18 normal WSIs; validation used 23 tumor WSIs from the official training set. Evaluation used 49 tumor and 22 normal WSIs from the official test set. Coordinates refer to pyramid level 1, not level 0. Candidates use a stride of 256 pixels with at least 30% tissue coverage. In [validation.json](data/camelyon16/validation.json) and [evaluation.json](data/camelyon16/evaluation.json), each public slide ID maps to runs `[row, first_column, last_column]` in grid units. For every column in the inclusive range, use `x = 256 * column` and `y = 256 * row`.
- **TCT:** Fitting used 2,000 of 2,005 tiles from 25 patients. The fitting CSVs retain sampled positions with no positive-area overlap with an abnormal-cell box. Each 2,048 × 2,048 validation or evaluation tile contributes all 64 positions on an 8 × 8 grid with 256-pixel spacing. [splits.json](data/tct/splits.json) maps `fitting`, `validation` and `evaluation` to tile IDs and their `patient_id` and `stem_sha256`. Group by `patient_id` for patient-level analyses, not for within-tile ranking.

To match a TCT tile to an original PNG, compare `stem_sha256` with `hashlib.sha256(path.stem.encode("utf-8")).hexdigest()` for a `pathlib.Path`. Use the exact filename without the directory or extension. The study IDs are pseudonyms; the filename hashes allow linkage to the source dataset and do not guarantee anonymity.

## Readouts and scores

Each `validation.parquet` or `evaluation.parquet` row has the three key columns above, four measurements and a `label`. Let `e` be the squared prediction error of one target RGB value. Clip the predicted log variance to [−12, 6], then exponentiate it to obtain `v`. Means give equal weight to all predicted target elements across the four passes.

| Column | Definition |
| --- | --- |
| `E` | Mean squared prediction error: `mean(e)` |
| `V` | Mean predictive variance: `mean(v)` |
| `mean_log_variance` | `mean(log(v))` using the natural logarithm |
| `mean_elementwise_ratio` | `mean(e / v)` |
| `label` | `1` positive, `0` negative, `-1` partial overlap |

- **N** is `E / V`, the ratio of patch means. It is not `mean_elementwise_ratio`.
- **NLL** is `(mean_elementwise_ratio + mean_log_variance) / 2`. **WNLL** is `alpha * mean_elementwise_ratio + (1 - alpha) * mean_log_variance`. Use one direction for the entire score: `+1` for high values first or `-1` for low values first.
- **EV, EN and VN** combine the two named terms in order. Compute N before standardization. Standardize each term across all candidates in the current image using the population standard deviation; constant vectors become zero. Apply the two signs and the weights `weight` and `1 - weight`. This within-image transformation uses no labels and estimates no parameters across images.
- Rank by descending directed score, then ascending `y`, then ascending `x`. Floor the percentage budget separately in each image: 10% of 64 gives six slots. Pooled recall divides total selected positives by total positives, not by the number of images.

## Labels and region links

A patch is positive if the union of abnormal annotations covers more than 30% of the patch **or** the patch covers more than 30% of any one region. Zero overlap is negative. Other overlaps are partial. Keep partial patches in the ranked list: they use slots but do not count as hits or enter positive–negative AUROC pairs. For within-image AUROC, use directed scores before coordinate tie-breaking (Section 2.5.3).

`regions.parquet` contains **evaluation only**. Each row links a patch key to `region_id` when the intersection exceeds 30% of the smaller of the patch and region areas. Regions are metastatic connected components on C16 and abnormal-cell boxes on TCT. A patch can link to multiple regions. A patch positive only through the union criterion may have no link, so use `label` for patch hits. Join the selected patch keys to the links and count unique `(image_id, region_id)` pairs and distinct linked images. For the region coverage rate, divide by the number of distinct pairs in the full link file (Appendix A.5).

## Use the model with your own parameters

Install a [PyTorch build](https://pytorch.org/get-started/locally/) for your platform in addition to the readout dependencies. The implementation was checked with PyTorch 2.0.1. The following example checks the interface with random initialization and synthetic input; it does not regenerate the study readouts.

```python
import torch
from models import FBESMAE
from inference import patch_readouts

model = FBESMAE().eval()
rgb = torch.rand(1, 3, 256, 256)
measurements = patch_readouts(model, rgb)
print({name: tuple(values.shape) for name, values in measurements.items()})
```

Use float32 RGB values in [0, 1] (divide 8-bit pixels by 255). `model(rgb, visible)` takes a boolean mask of shape `(batch, 64)` with 16 true entries per patch and returns predicted means, raw log variances and targets for 48 blocks. `models.gaussian_nll` implements Equation 7. For inference, the four fixed masks in Appendix A.2 make every block visible once and a target three times. `model.eval()` sets PyTorch inference behavior for either split; it does not load any data.

The RGB encoder sees only visible blocks. The frequency-band energy summary (FBES) filters the **full patch** before pooling energies at visible positions, so masked pixels can influence the summary. Small numerical differences can arise from floating-point reduction order. For comparisons on the study predictions, use the supplied readouts directly.

## Training summary and archived replicate tables

All models used Adam (`lr = 0.001`, batch size `16`). Joint and staged FBES-MAE runs used seeds `2026`, `2027` and `2028`. The joint runs used epoch 3 on C16 and epoch 15 on TCT. All staged runs used epoch 15 of each stage.

For the single-seed runs (`2026`), the selected epochs (C16/TCT) were 11/14 for AE, 15/15 for MemAE and 3/14 for the no-FBES control. Selection used the lowest internal holdout NLL except for the fixed three epochs of the C16 control.

The repository provides the FBES-MAE architecture, data splits, within-image scoring code and patch readouts from the primary joint models (seed `2026`). It includes no training scripts or trained weights.
See [TRAINING_AND_REPLICATES.md](TRAINING_AND_REPLICATES.md) for training settings, per-seed differences, raw hit counts at four budgets and all within-model comparisons for the no-FBES control.

## Source data and attribution

- **CAMELYON16**, Computational Pathology Group, Radboud University Medical Centre: [challenge portal](https://camelyon16.grand-challenge.org/), [AWS data and annotations](https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16/README.md), [CC0 1.0](https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16/license.txt).
- **HMCHH-TCT-CellDet**, Xuan Zhang, Jianxin Ji, Qi Zhang, Xiaohan Zheng, Kaiyuan Ge, Menglei Hua, Lei Cao and Liuying Wang (2025). [A large annotated cervical cytology images dataset for AI models to aid cervical cancer screening](https://doi.org/10.6084/m9.figshare.27901206.v1). Figshare, version 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset article](https://doi.org/10.1038/s41597-025-04374-5).

The study selected images, defined splits and patch grids, derived labels and links from annotations, replaced TCT identifiers and computed model readouts. Cite the original data providers when reusing their material. The code in this repository is released under the MIT License (see `LICENSE`); source datasets and derived material remain subject to their respective upstream licenses above.
