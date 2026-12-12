

<!-- Light mode -->

![FER-UNIZG (light)](assets/logo_light_eng.png#gh-light-mode-only)

<!-- Dark mode -->

![FER-UNIZG (dark)](assets/logo_dark_eng.png#gh-dark-mode-only)

# Local versus Global: Comparison of Convolutional and Transformer Models for Skin Lesion Classification with an Emphasis on Resources
[![Python 3.15](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white&style=for-the-badge)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)
[![Kaggle model](https://img.shields.io/badge/Kaggle-vhrabar%2Flvg-20BEFF?logo=kaggle&logoColor=white&style=for-the-badge)](https://www.kaggle.com/models/vhrabar/lvg)
[![HAM10000](https://img.shields.io/badge/data-HAM10000-orange?style=for-the-badge)](https://doi.org/10.7910/DVN/DBW86T)

## Usage

```bash
uv run --group <cpu/cuda/rocm> lvg {train,validate,predict,evaluate,export,compare} [options] [section.key=value ...]
```

| Group      | Param                | Default                     | Description                                              |
|------------|---------------------------|-----------------------------|----------------------------------------------------------|
| all        | `--device`                | auto                        | `cuda:index` (NVIDIA / AMD), `mps` (Apple) or `cpu` (Any)                                   |
| `train`    | `--config`                | `configs/base.toml`         | Base config                                              |
|            | `--runs-root`             | `runs`                      | Parent directory of runs                                 |
|            | `--force`                 | off                         | Rerun an existing run                                |
| `train`, `evaluate`, `compare` | `--n-boot` | `1000`                   | Lesion-level bootstrap resamples                         |
| `evaluate`, `compare` | `--bootstrap-seed` | `42`                     | Bootstrap RNG seed                                       |
| `validate`, `predict`, `evaluate` | `--run` | required                 | Run directory                                            |
| `validate`, `predict` | `--checkpoint` | `best`                      | `best` (best val macro-F1) or `last`                     |
| `predict`, `evaluate`, `export`, `compare` | `--split` | `test`       | `val` or `test`                                          |
| `predict`  | `--output`                | `<run>/predictions_<split>.csv` | Predictions file                                     |
| `export`   | `--runs-root`             | `runs`                      | Parent directory of evaluated runs                       |
|            | `--output`                | `<runs-root>/results_<split>.csv` | Results table, mean/std across seeds             |
| `compare`  | `--run-a`, `--run-b`      | required                    | Baseline and compared run, reports b − a with 95% CI     |
|            | `--split-file`            | `data.split_file` of run a  | Split CSV with image sources                             |
|            | `--output`                | none                        | Optional JSON output                                     |
| `data.`    | `root`                    | `$LVG_DATA_ROOT` or `data`  | Dataset directory                                        |
|            | `split_file`, `fold`      | 5-fold split, `0`           | Split CSV and validation fold                            |
|            | `image_size`, `use_mask`  | `224`, `false`              | Input size, lesion mask as 4th channel                   |
|            | `num_workers`             | `4`                         | DataLoader workers                                       |
| `model.`   | `name`, `pretrained`      | `resnet18`, `true`          | Registered model, ImageNet init                          |
| `train.`   | `seed`, `deterministic`   | `0`, `false`                 | Seed and deterministic algorithms                        |
|            | `epochs`, `batch_size`    | `30`, `64`                  |                                                          |
|            | `optimizer`, `lr`, `weight_decay` | `adamw`, `3e-4`, `0.05` |                                                       |
|            | `warmup_epochs`, `grad_clip`, `amp` | `2`, `1.0`, `true`  | Linear warmup then cosine, AMP on CUDA only              |
|            | `class_weights`           | `none`                      | `none`, `inverse`, `sqrt_inverse`, `effective_number`    |
|            | `early_stopping_patience` | `7`                         | Epochs without val macro-F1 improvement, `0` disables    |

### Options

| Parameter             | Value              | Meaning                                                         |
|-----------------------|--------------------|-----------------------------------------------------------------|
| `model.name`          | `resnet18`, …      | TODO: ResNets (TODO #10)                                             |
|                       | `vit_s16`          | TODO: ViT-S/16 (TODO #9)                                             |
|                       | `unet`             | TODO: U-Net (TODO #8)                                                |
|                       | `stub`             | Constant-output faux model for tests             |
| `model.pretrained`    | `true` / `false`   | ImageNet weights / random init                                  |
| `data.use_mask`       | `true` / `false`   | RGB + lesion mask (4 channels) / RGB only                       |
| `train.optimizer`     | `adamw`            | AdamW                                                           |
| `train.class_weights` | `none`             | Unweighted cross-entropy                                        |
|                       | `inverse`          | `1 / n_c`                                                       |
|                       | `sqrt_inverse`     | `1 / sqrt(n_c)`                                                 |
|                       | `effective_number` | `(1 - beta) / (1 - beta^n_c)`, `beta` = 0.999                              |


## Authors

| Name          | GitHub                                             | Role        | Responsibilities                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
|---------------|----------------------------------------------------|-------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Vedran Hrabar | [@vhrabar](https://github.com/vhrabar)             | Team Member | [Project setup](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/1), [EDA](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/3), [Experiment framework](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/4), [ViT-S/16](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/9), [Training](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/12), [Report](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/13)                                                                                             |
| Alen Jurina   | [@alenjurina](https://github.com/alenjurina)       | Team Lead   | [Project setup](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/1), [Literature review](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/2), [Augmentation](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/5), [U-Net](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/8), [Report](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/13)                                                                                                                                                                         |
| Karlo Krznar  | [@KarloKrznar](https://github.com/KarloKrznar)     | Team Member | [Literature review](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/2), [Evaluation metrics](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/6), [Efficiency metrics](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/7), [U-Net](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/8), [Report](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/13)                                                                                                                                                              |
| Antonio Tolić | [@antoniotolic](https://github.com/antoniotolic)   | Team Member | [EDA](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/3), [Augmentation](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/5), [ResNets](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/10), [Report](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/13)                                                                                                                                                                                                                                                                       |
| Roko Vrdoljak | [@Rolex134](https://github.com/Rolex134)           | Team Member | [EDA](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/3), [Experiment framework](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/4), [Evaluation metrics](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/6), [Efficiency metrics](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/7), [ViT-S/16](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/9), [ResNets](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/10), [Report](https://github.com/vhrabar/local-vs-global-skin-lesions/issues/13) |

## AI Usage Disclaimer
In accordance to the class policy, generative AI tools were used exclusively for:
- Grammar and linguistic checks
- LaTeX formatting corrections

All affected commits are marked with the `Assisted-by: <Tool>, <Model> (spec)` tag

## License
This project is licensed under the [MIT](LICENSE) license.

Copyright © 2026 Vedran Hrabar, Alen Jurina, Karlo Krznar, Antonio Tolić, Roko Vrdoljak
