# 项目说明：5300 WiFi 域泛化实验子项目

## 1. 项目定位

当前目录是一个独立的 5300 WiFi CSI 实验子项目，主要用于 5300 数据集上的域泛化（Domain Generalization, DG）训练与评估。

项目围绕人体动作分类任务展开，输入是 WiFi CSI 幅度序列，可使用原始时序、STFT 时频图，或 raw + STFT 双分支表示。当前代码支持的训练方法包括：

- `erm`：标准交叉熵经验风险最小化基线。
- `cdcl`：当前实现为 Wi-C2I / CST-CCL 风格的通道反事实一致性训练。
- `cfi`：Channel Fisher Invariance，使用通道反事实方向上的预测敏感性正则。

README 中强调该目录是隔离子项目：

- 不从 `src/*` 导入。
- 不从 `fishr/*` 导入。
- 使用 `./data/5300/...` 下的数据文件。
- 实验结果写入专用输出目录。

## 2. 目录结构

当前目录下的主要文件如下：

- `train.py`：命令行入口的轻包装，设置导入路径后调用 `main.main()`。
- `main.py`：实验主入口，负责读取配置、加载数据、划分 leave-one-environment-out folds、构建 dataloader/model/optimizer/scheduler，并汇总每个 seed 的结果。
- `data.py`：数据集、数据加载、预处理后归一化、环境划分、raw/STFT/双分支 dataloader 构建。
- `models.py`：MSSE CNN 模型定义，包括单分支分类器和 raw + STFT 双分支融合模型。
- `engine.py`：训练循环、验证/测试评估、早停、学习率调度、结果文件保存。
- `losses.py`：ERM、CDCL/Wi-C2I、CFI 损失和通道反事实样本构造。
- `preprocess.py`：时序预处理，包括去 DC、线性 detrend、中值滤波。
- `transforms.py`：STFT 特征计算与 STFT 归一化。
- `metrics.py`：分类指标与混淆矩阵绘图。
- `profile_model.py`：模型参数量、输入形状和推理性能 profiling 工具。
- `stft_data_show.py`：按环境和类别抽样并绘制 STFT 网格图的可视化工具。
- `README.md`：项目原始说明。
- `outputs_cdcl_1/`、`outputs_cdcl_1_erm/`：已有实验输出目录。
- `__init__.py`：包标记文件。

注意：README 示例中提到 `configs/...json`，但当前目录实际未包含 `configs` 文件夹；已有输出摘要里的完整配置保存在各自的 `summary_seed_42.json` 中，可作为重建配置的参考。

## 3. 运行入口

标准入口是：

```bash
python train.py --config <config.json>
```

`train.py` 会把当前目录和父目录加入 `sys.path`，然后调用 `main.py` 中的 `main()`。

README 中给出的示例是：

```bash
python train.py --config configs/5300_cdcl_raw_stft_dual_example.json
```

但当前目录没有该配置文件，需要先准备或从已有 `summary_seed_42.json` 的 `config` 字段还原。

辅助工具：

```bash
python stft_data_show.py --config <config.json> --samples_per_class 2 --seed 42 --save_path stft_5300_env_class_grid.png
python profile_model.py --config <config.json> --device cpu
```

## 4. 数据约定

训练配置中的 `dataset` 块通常包含：

- `x_path`：CSI 输入，期望为 `.npy`，形状 `[N, T, F]`。
- `y_path`：类别标签，长度为 `N`。
- `env_path`：环境/域标签，长度为 `N`。
- `subject_path`：可选 subject id，用于 grouped split。
- `sample_id_path`：可选 sample id，用于 grouped split。
- `num_classes`：类别数。
- `win_len`、`feature_size`：数据窗口长度和特征维度说明。

已有实验配置指向的数据为：

```text
./data/5300/5300_x.npy
./data/5300/5300_y.npy
./data/5300/5300_env.npy
./data/5300/5300_subject.npy
./data/5300/5300_sample_id.npy
```

当前已有配置中的任务类别名为：

```text
empty, jump, pick, run, sit, walk, wave
```

## 5. 数据划分与输入表示

`main.py` 使用 `outer_settings` 定义 leave-one-environment-out 训练/测试划分。已有实验使用 3 个 fold：

- train env `0,1`，test env `2`
- train env `0,2`，test env `1`
- train env `1,2`，test env `0`

训练/验证划分由 `data.split_by_env_loeo()` 完成。支持：

- `split_mode = random`：每个训练环境内随机划分 train/val。
- `split_mode = grouped`：按 `subject`、`sample_id` 或 `subject+sample_id` 分组划分，避免 train/val 组重叠。

输入表示由 `input_representation` 控制：

- `raw`：原始时序输入，模型输入形状约为 `[B, C, T, F]`。
- `stft`：STFT 时频图输入，STFT 输出形状约为 `[N, F_raw, T_bins, Freq_bins]`。
- `raw_stft_dual`：raw 和 STFT 双分支输入。

raw 输入模式由 `model_params.raw_input_mode` 控制：

- `raw`：仅使用原始幅度通道。
- `raw_delta`：堆叠原始幅度和一阶时间差分通道。

## 6. 预处理与 STFT

`preprocess.py` 默认配置：

```json
{
  "sampling_rate_hz": 500,
  "dc_remove": true,
  "detrend": true,
  "median_filter": {
    "enable": true,
    "kernel_size": 5
  }
}
```

预处理步骤包括：

- 去 DC：沿时间维减均值。
- 线性 detrend：估计并移除线性趋势。
- 时间维中值滤波：使用 PyTorch 的 unfold + median 实现。

`transforms.py` 默认 STFT 配置：

```json
{
  "enable": true,
  "n_fft": 256,
  "win_length": 256,
  "hop_length": 64,
  "window": "hann",
  "power": 2.0,
  "log_compress": true,
  "freq_max_hz": 40.0
}
```

STFT 计算前会先做 temporal median residual，即减去每条样本沿时间维的中位数。STFT 后可做 `log1p` 压缩，并按 `freq_max_hz` 截断频率范围。

## 7. 模型结构

当前唯一支持的模型名是：

```text
msse_cnn
```

核心结构在 `models.py`：

- `SEBlock`：Squeeze-and-Excitation 注意力模块，可通过 `use_se` 开关。
- `MSSEBlock`：多分支 2D 卷积块，不同分支使用不同时间/频率卷积核，输出拼接后 BatchNorm、SE、残差连接、ReLU。
- `MSSEEncoder`：stem + 三个 MSSEBlock + 两次 MaxPool + AdaptiveAvgPool。
- `MSSEClassifier`：单分支 raw 或 STFT 分类器。
- `RawStftDualMSSE`：raw encoder 和 STFT encoder 双分支，特征拼接后通过 MLP 融合分类。

模型可配置项包括：

- `stem_channels`
- `block_base_channels`
- `raw_block_base_channels`
- `stft_block_base_channels`
- `branch_kernels`
- `raw_branch_kernels`
- `stft_branch_kernels`
- `se_reduction`
- `use_se`
- `classifier_hidden_dim`
- `fusion_hidden_dim`
- `dropout`

归一化层在代码中固定为 `BatchNorm2d`。

## 8. 训练流程

`main.run_experiment()` 的主要流程：

1. 读取 JSON 配置。
2. 设置随机种子。
3. 加载 `x/y/env` 以及可选 `subject/sample_id`。
4. 按 `outer_settings` 做 leave-one-environment-out fold。
5. 构建 dataloader，并在训练集统计量上做归一化。
6. 构建 `msse_cnn` 模型。
7. 构建 optimizer 和可选 scheduler。
8. 调用 `engine.train_and_evaluate()` 完成训练、验证、测试和产物保存。
9. 每个 seed 汇总所有 fold 的平均指标和标准差。

训练支持的常用配置：

- 优化器：`adamw` 或 `sgd`。
- `optimizer_mode = single` 或 `two_stage`。
- `min_learning_rate` 存在时使用 `ReduceLROnPlateau`。
- `early_stopping_patience` 和 `early_stopping_min_delta` 控制早停。
- `label_smoothing`、`grad_clip`、`weight_decay`、`batch_size` 等常规训练参数。
- `env_balanced_batch = true` 时使用 `WeightedRandomSampler` 平衡环境采样。

验证集模型选择指标由 `train.selection_metric` 控制，支持：

- `val_acc`
- `worst_env_val_acc`
- `worst_env_val_acc_minus_gap`
- `mean_env_val_acc`
- `mean_env_val_f1`

## 9. 损失函数与方法

### ERM

`erm` 只使用交叉熵：

```text
CE(f(x), y)
```

### CDCL / Wi-C2I / CST-CCL

当前 `method = cdcl` 在 `losses.py` 中实现为通道风格反事实一致性：

```text
x_cf = sigma_t(x_j) * (x_i - mu_t(x_i)) / (sigma_t(x_i) + eps) + mu_t(x_j)
```

其中 donor `x_j` 默认优先来自不同环境。主要目标为：

```text
CE(f(x_i), y_i) + lambda_ccl * KL(stopgrad(p_i) || p_i_cf)
```

raw + STFT 双分支模式下，raw 分支会物理构造反事实幅度；STFT 分支默认用 `channel_scale` 近似，因为 STFT 特征已在 dataloader 阶段预计算，训练中不会重新对反事实 raw 做 STFT。

重要配置：

- `lambda_ccl`
- `ccl_anneal_epochs`
- `cross_env_static`
- `style_eps`
- `style_ratio_clip`
- `style_strength`
- `temperature`
- `symmetric_kl`
- `detach_teacher`
- `stft_counterfactual_mode`

### CFI

`cfi` 使用同一套通道反事实变换，但不对反事实样本施加 hard label。目标为：

```text
CE(f(x), y) + lambda * KL(stopgrad(p(x)) || p(T_theta(x))) / (||theta||^2 + eta)
```

重要配置：

- `lambda`
- `anneal_epochs`
- `eta`
- `temperature`
- `theta_normalize`
- `cross_env_static`
- `style_ratio_clip`
- `stft_counterfactual_mode`

## 10. 输出产物

每个 fold 的输出目录命名格式：

```text
<output_root>/<dataset_name>/<model>/<method>/seed_<seed>/fold_<idx>_train_<envs>__test_<env>/
```

每个 fold 典型产物：

- `summary.json`：该 fold 的最佳 epoch、验证指标、最终测试指标和产物路径。
- `train_penalty_epoch.csv`：逐 epoch 的训练损失、验证指标、正则项/惩罚项统计。
- `classification_report_test.json`：测试集分类报告。
- `pred_class_hist_test.json`：测试集预测类别分布。
- `confusion_matrix_count.png`：计数混淆矩阵。
- `confusion_matrix_normalized.png`：归一化混淆矩阵。
- `loss_curve_best_epoch.png`：训练/验证损失曲线并标注最佳 epoch。

每个 seed 的汇总文件：

```text
summary_seed_<seed>.json
```

该文件保存所有 fold 结果、聚合均值/标准差，以及完整实验配置。

## 11. 当前已有实验结果

当前目录已有两个输出目录：

- `outputs_cdcl_1/`
- `outputs_cdcl_1_erm/`

它们都保存为 `5300_amp/msse_cnn/cdcl/seed_42/...`。其中 `outputs_cdcl_1_erm` 的方法目录仍叫 `cdcl`，但配置里 `cdcl.lambda_ccl = 0.0`，因此更接近关闭 CCL 正则的对照实验。

`outputs_cdcl_1` 聚合结果：

- seed：42
- fold 数：3
- `test_acc_mean`：约 0.8501
- `test_acc_std`：约 0.0363
- `test_f1_mean`：约 0.8495
- `test_f1_std`：约 0.0375

`outputs_cdcl_1_erm` 聚合结果：

- seed：42
- fold 数：3
- `test_acc_mean`：约 0.6201
- `test_acc_std`：约 0.0416
- `test_f1_mean`：约 0.6248
- `test_f1_std`：约 0.0394

从现有摘要看，开启 `lambda_ccl = 1.0` 的 `outputs_cdcl_1` 在测试域泛化指标上明显高于 `lambda_ccl = 0.0` 的对照输出。

## 12. 依赖推断

项目没有在当前目录提供 `requirements.txt` 或环境文件。根据 import 推断至少需要：

- Python 3
- numpy
- torch
- scikit-learn
- matplotlib
- tqdm

如使用 CUDA，需要匹配本机 CUDA/PyTorch 版本。

## 13. 开发注意事项

- 当前目录不是 git 仓库。
- 当前环境中 `rg.exe` 执行被拒绝，后续本地搜索可使用 PowerShell 的 `Get-ChildItem` / `Select-String`。
- README 提到的配置文件目录当前不存在；如果要复现实验，优先从 `outputs_cdcl_1/.../summary_seed_42.json` 的 `config` 字段导出配置。
- 代码假设数据文件位于 `./data/5300/...`，但当前目录未列出 `data/` 文件夹；运行前需要确认数据路径存在。
- 输出摘要中的 artifact 路径带有 `./5300_cdcl/...` 前缀，而当前实际输出目录在本目录下是 `outputs_cdcl_1/` 和 `outputs_cdcl_1_erm/`；这可能来自原始运行目录迁移，引用产物时应以当前实际文件路径为准。
- 修改训练逻辑时要同时关注 `engine.py` 的日志列名，因为 `train_penalty_epoch.csv` 为兼容旧字段保留了许多 CDCL/CFI 统计列。
- `losses.py` 中部分旧函数名保留为向后兼容包装，实际 CDCL 已经是新的 Wi-C2I / CST-CCL 风格实现。

## 14. 快速上手建议

如果后续要继续实验，建议先做三件事：

1. 从已有 `summary_seed_42.json` 抽取 `config` 字段，保存为新的 JSON 配置文件。
2. 确认 `./data/5300/` 下五个 `.npy` 文件存在。
3. 用较小 epoch 或 `profile_model.py` 先验证数据形状、模型输入形状和设备可用性，再启动完整训练。
