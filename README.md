# 5300_train Subproject

This is an isolated subproject for 5300 WiFi DG experiments.

## Isolation

- No import from `src/*`
- No import from `fishr/*`
- Uses the same dataset files at `./data/5300/...`
- Outputs are written to dedicated experiment output directories

## Entry

```bash
python train.py --config configs/5300_cdcl_raw_stft_dual_example.json
```

## Preprocess Block

- `sampling_rate_hz`
- `dc_remove`
- `detrend`
- `median_filter.enable/kernel_size`

## Model Params

- `raw_input_mode` (`raw_delta` or `raw`)
- `use_se`
- `se_reduction`
- `stem_channels`
- `block_base_channels` or branch-specific channel lists
- `branch_kernels` or branch-specific kernel lists
- `fusion_hidden_dim`
- `dropout`

Normalization is fixed to BatchNorm in code.

## STFT Block

- `n_fft`
- `win_length`
- `hop_length`
- `window` (`hann` or `hamming`)
- `power`
- `log_compress`
- `freq_max_hz`

## Input Representation

- `raw`
- `stft`
- `raw_stft_dual`

## Methods

- `erm`: standard cross-entropy baseline
- `cdcl`: Wi-C2I / CST-CCL, a clean channel-style counterfactual consistency objective
- `cfi`: Channel Fisher Invariance

### CDCL / Wi-C2I Config

The existing method name `cdcl` now runs the proposed channel-style counterfactual consistency loss:

```json
"cdcl": {
  "lambda_ccl": 0.5,
  "ccl_anneal_epochs": 10,
  "cross_env_static": true,
  "style_eps": 0.000001,
  "style_ratio_clip": [0.5, 2.0],
  "style_strength": 1.0,
  "temperature": 1.0,
  "symmetric_kl": false,
  "detach_teacher": true,
  "stft_counterfactual_mode": "channel_scale"
}
```

For raw CSI amplitude, the counterfactual sample is constructed as
`x_cf = sigma_t(x_j) * (x_i - mu_t(x_i)) / (sigma_t(x_i) + eps) + mu_t(x_j)`, where `x_j` is preferably sampled from another source environment. The training loss is `CE(f(x_i), y_i) + lambda_ccl * KL(stopgrad(p_i) || p_i_cf)`. The STFT branch uses per-subcarrier `channel_scale` by default because STFT tensors are precomputed before training; this approximates recomputing `STFT(x_cf - median(x_cf))` without changing the dataloader.

### CFI Config

```json
"cfi": {
  "lambda": 0.5,
  "anneal_epochs": 0,
  "eta": 0.001,
  "temperature": 1.0,
  "theta_normalize": true,
  "cross_env_static": true,
  "style_ratio_clip": [0.5, 2.0],
  "stft_counterfactual_mode": "channel_scale"
}
```

CFI uses the same channel-style counterfactual transform as CDCL, but it does not apply a hard label to the counterfactual sample. It minimizes the normalized KL divergence `KL(stopgrad(p(x)) || p(T_theta(x))) / (||theta||^2 + eta)`, which approximates the predictor's Fisher sensitivity along static-channel perturbation directions.

## Outputs Per Fold

- `summary.json`
- `train_penalty_epoch.csv`
- `classification_report_test.json`
- `pred_class_hist_test.json`
- `confusion_matrix_count.png`
- `confusion_matrix_normalized.png`
- `loss_curve_best_epoch.png`

Full experiment config is saved once per seed in `summary_seed_*.json`.

## Utilities

```bash
python stft_data_show.py --config configs/5300_adg_raw_stft_dual.json --samples_per_class 2 --seed 42 --save_path stft_5300_env_class_grid.png
python profile_model.py --config configs/5300_adg_raw_stft_dual.json --device cpu
```
