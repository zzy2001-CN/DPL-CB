# DPL-CB

PyTorch implementation for **Semi-Supervised Polyp Lesion Segmentation via Dual-Term Prototype Learning and Cross-Branch Consistency Learning**.

A ResNet-34 encoder and U-Net decoder feed a classifier and a prototype projection branch. An EMA teacher generates pseudo-labels from weak views. At inference, only the student or teacher classifier is evaluated.

## Method map

| Manuscript component | Implementation |
| --- | --- |
| Student and teacher backbone | [DPLCBNet](dpl_cb/model.py) |
| Multi-subclass sampling | [sample_subclasses](dpl_cb/sampling.py) |
| Dual-Term Prototype Learning (DPL) | [short_term_contrastive_loss and LongTermPrototypeMemory](dpl_cb/dpl.py) |
| Cross-Branch Consistency Learning (CB) | [cross_guidance_loss and symmetric_kl_loss](dpl_cb/cb.py) |
| Reliable Pseudo-Label Filtering (PLF) | [filter_pseudo_labels and pseudo_label_loss](dpl_cb/plf.py) |
| Total loss and EMA updates | [train_step, dual_term_loss and cross_branch_loss](dpl_cb/objective.py) |
| Paired transforms, two-stream batches and strong views | [data](dpl_cb/data.py), [sampler](dpl_cb/sampler.py), [augmentation](dpl_cb/augment.py) |
| Dice, IoU and MAE | [image_scores](dpl_cb/metrics.py) |

## Installation

Environment used for development: Python 3.10, PyTorch 2.5.1 and torchvision 0.20.1. In a fresh virtual environment, run the commands below from the repository root.

```bash
python -m pip install -r requirements.txt
```

Training uses ImageNet weights for ResNet-34 by default. Use `--no-pretrained` for random initialization without downloading weights. Evaluation works offline. Use `--device cpu` to force CPU execution.

## Data

Supply the predefined splits under the directory passed to `--data`. Match image and mask filenames by stem, for example `001.jpg` and `001.png`. Masks are single-channel binary images with values 0/255.

```text
data/
  Kvasir_SEG/
    Train/
      images/
      masks/
    Valid/
      images/
      masks/
    Test/
      images/
      masks/
```

| Dataset folder | Train | Valid | Test | Labeled fractions |
| --- | ---: | ---: | ---: | --- |
| Kvasir_SEG | 600 | 200 | 200 | 1/8, 1/4, 1/2 |
| CVC_ClinicDB | 367 | 123 | 122 | 1/8, 1/4, 1/2 |
| CVC_ColonDB | 228 | 76 | 76 | 1/8 |
| ETIS_LaribPolypDB | 118 | 39 | 39 | 1/8 |

Prepare each dataset separately. Keep Kvasir_SEG patients disjoint across splits. The loader accepts the legacy folder name `kvasir_SEG` too. A seeded shuffle selects the labeled subset from sorted training filenames. Only selected training masks are read. The repository contains no images, patient identifiers, split lists or trained weights.

## Train and evaluate

```bash
python train.py --data data --dataset Kvasir_SEG --fraction 1/8 --variant IV
python evaluate.py runs/Kvasir_SEG/1_8/IV/student.pt --data data --dataset Kvasir_SEG --predictions predictions
```

Train and evaluate on the same dataset. The default run directory is `runs/<dataset>/<fraction>/<variant>/`. Use a distinct `--output` for each repeated run to avoid overwriting checkpoints. The run stores settings, selected training filenames, the best validation scores, and paired student and teacher weights at the epoch with the highest aggregate student validation score. Pass `teacher.pt` to evaluate the EMA model. Prediction masks are optional 320 × 320 PNGs.

## Training protocol and ablations

Each batch contains two labeled and two unlabeled samples. Training uses 320 × 320 resizing, flips, rotation, random zoom and a 224 × 224 crop. Strong views add intensity perturbations, noise, grayscale conversion, blur and CutOut stochastically. Validation and testing use 320 × 320 inputs.

| `--variant` | PLF | CB | DPL |
| --- | :---: | :---: | :---: |
| Suponly | – | – | – |
| I | ✓ | – | – |
| II | ✓ | ✓ | – |
| III | – | – | ✓ |
| IV (default) | ✓ | ✓ | ✓ |

Variant II retains the prototype predictions required for cross-guidance with the DPL loss disabled. Variant III uses hard teacher predictions without PLF or the pseudo-label loss. Vary `--subclasses` for the number of entropy groups and prototype slots per class. Use `--tau-c` and `--tau-h` for the PLF thresholds. See `python train.py --help` for all coefficients.

The optimization defaults are SGD, learning rate 0.001, EMA decay 0.99 and 500 epochs by default. The Gaussian ramp reaches its maximum at epoch 200. Prototype memory accumulates during the first 10 epochs before the DPL and CB losses start. The DPL coefficient of 0.05 and inner prototype KL coefficient of 0.2 preserve the original effective weights of 0.05 for TCL and 0.01 for prototype KL before ramp scaling.

## Configuration

The commands above use the 1/8 protocol. The original training defaults use 1/2 labeled data and 500 epochs. Set `--epochs 300` for the manuscript schedule. By default, the PLF confidence threshold ramps from 0.85 to 0.70 over 1,000 steps, with an entropy threshold of 0.50 and a two-pixel boundary exclusion. Use `--threshold-steps 0` for a fixed confidence threshold and `--boundary-radius 0` to disable boundary exclusion.

Validation retains the original aggregate checkpoint selection rule. The evaluation command reports image-averaged soft Dice, foreground IoU and MAE in percent. For compatibility, the original metric code substitutes one for a zero true-positive count before computing IoU.

## Acknowledgments

This release retains the [MIT license and VSISLab copyright notice](LICENSE-VSISLab) from the supplied codebase. The development implementation draws on Mean Teacher, confidence-ranked features and bi-level prototypes (CoBiNet), and the [Polyp-Seg](https://github.com/Yuqi-cuhk/Polyp-Seg) evaluation and transform conventions. The Gaussian consistency schedule follows [Temporal Ensembling for Semi-Supervised Learning](https://arxiv.org/abs/1610.02242).
