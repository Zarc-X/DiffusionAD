# ATTN 改进链路全面总结（从原模型到当前）

## 1. 总览结论

在当前这条实验线中，`ATTN` 仍然是综合最优方案（速度与精度折中最好），但其核心短板仍集中在**像素级定位指标（Pixel-AP / Pixel-F1）**，尤其在 `transistor` 与 `carpet` 类别。

本次总结覆盖：

1. 从原模型开始，ATTN 链路做过哪些模型/算法改动。
2. 各阶段改动的目标与代码落点。
3. 定量效果对比（3类：carpet/screw/transistor）。
4. 当前可得出的确定性结论。

---

## 2. DiffusionAD 原方法起点（method-first）

这一节先说明我们复现实验链路所依赖的原始方法，再在下一节说明“我们具体改了哪里”。

### 2.1 原方法的任务分解

DiffusionAD 在当前实现中可以理解为两段式：

1. 重建段：扩散模型做一步条件去噪，得到用于异常对比的重建结果。  
2. 分割段：将原图与重建结果拼接后输入分割网络，输出像素级异常图。

对应训练主流程见 [train_mamba_recon.py](train_mamba_recon.py)。

### 2.2 原方法的核心扩散机制（双路径）

原始训练是双路径时间尺度：normal 路径 + noisier 路径。

1. 先采样 normal 时间步，得到 normal 路径噪声估计。  
2. 再采样 noisier 时间步，得到高噪路径估计。  
3. 将高噪路径结果重投影到 normal 时间步，构造 guidance 残差。  
4. 用该残差修正 normal 路径噪声估计，再反推条件重建结果。  
5. 训练损失对 normal/noisier 两路噪声损失求和，并仅在正常样本上聚合。

关键代码锚点：

- 双路径入口： [models/DDPM.py](models/DDPM.py#L802)
- noisier 时间步采样： [models/DDPM.py](models/DDPM.py#L910)
- 双路径损失聚合： [models/DDPM.py](models/DDPM.py#L917)
- guidance 噪声修正： [models/DDPM.py](models/DDPM.py#L929)

### 2.3 原方法的重建主干（ATTN UNet）

在我们这条主线里，重建主干保持 attention UNet（非 mamba）：

- AttentionBlock 定义： [models/Recon_subnetwork.py](models/Recon_subnetwork.py#L95)
- UNet 主体定义： [models/Recon_subnetwork.py](models/Recon_subnetwork.py#L220)
- 多尺度 attention 注入： [models/Recon_subnetwork.py](models/Recon_subnetwork.py#L297) 与 [models/Recon_subnetwork.py](models/Recon_subnetwork.py#L358)
- 中间瓶颈 attention： [models/Recon_subnetwork.py](models/Recon_subnetwork.py#L327)

---

## 3. 我们在 DiffusionAD 原方法上的改动（ATTN 主线）

下面每一项都可以理解为对第 2 节“原方法流程”中某个环节的替换、重加权或约束。

### 3.1 将双路径近似为单路径（核心提速改动）

对应原方法第 2.2 中的“双路径 normal+noisier”，我们引入了单路径近似：

1. 保留 normal 主路径。  
2. 用单路径代理近似缺失的高噪分支信息。  
3. 继续使用 guidance 残差框架，但避免完整双前向带来的开销。

代码锚点：

- 单路径开关与主分支： [models/DDPM.py](models/DDPM.py#L821)
- 单路径损失缩放： [models/DDPM.py](models/DDPM.py#L822)
- 单路径 residual 强度： [models/DDPM.py](models/DDPM.py#L829)
- eval 对应逻辑： [models/DDPM.py](models/DDPM.py#L940)

影响（定性）：

- 是当前 ATTN 主线速度优势的重要来源。  
- 但对像素级定位提升有限，后续短板仍集中在 Pixel-AP/F1。

### 3.2 在 guidance 上引入分段调度（timestep schedule）

对应原方法第 2.2 的固定 guidance 强度，我们改为分段调度：

1. 早/中/晚时间段使用不同权重。  
2. 通过时间段差异抑制过强或过弱 guidance 引起的训练波动。

代码锚点：

- 分段权重构建： [models/DDPM.py](models/DDPM.py#L377)
- 训练/评估调用： [models/DDPM.py](models/DDPM.py#L845) 与 [models/DDPM.py](models/DDPM.py#L964)

影响（定性）：

- 对 image-level 稳定性和速度-精度折中有帮助。  
- 仍不足以单独解决 transistor/carpet 的像素定位缺口。

### 3.3 将训练目标和选模目标参数化

对应原方法中较固定的损失与模型选择策略，我们把关键权重全部外置到配置：

1. 训练损失可按 noise / focal / smooth_l1 三项重加权。  
2. early-stop 评分可按 image/pixel AUROC、AP、F1 六项重加权。

代码锚点：

- 监控分数构建： [train_mamba_recon.py](train_mamba_recon.py#L263)
- Pixel-AP/Pixel-F1 监控项： [train_mamba_recon.py](train_mamba_recon.py#L268) 与 [train_mamba_recon.py](train_mamba_recon.py#L270)
- 训练损失权重读取： [train_mamba_recon.py](train_mamba_recon.py#L501)
- 实际损失组合： [train_mamba_recon.py](train_mamba_recon.py#L573)

影响（定性）：

- 使“针对短板定向调参”成为可能（例如 shortfix_v1）。  
- 但仅靠选模权重本身并不能弥合 Pixel-AP/F1 与论文的差距（后文有定量证明）。

---

## 4. 配置链路：从 baseline 到 shortfix_v1

### 4.1 baseline（ATTN 主线）

配置： [args/args_attn_unidir_singlepath_tschedule.json](args/args_attn_unidir_singlepath_tschedule.json)

关键点：

- `recon_mamba_mode = none`（保持 attention）见 [args/args_attn_unidir_singlepath_tschedule.json](args/args_attn_unidir_singlepath_tschedule.json#L59)
- 启用单路径：`diffusion_single_path = 1` 见 [args/args_attn_unidir_singlepath_tschedule.json](args/args_attn_unidir_singlepath_tschedule.json#L67)
- 启用分段 guidance：见 [args/args_attn_unidir_singlepath_tschedule.json](args/args_attn_unidir_singlepath_tschedule.json#L78)

### 4.2 shortfix_v1（面向短板的参数修正）

配置： [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json)

相对 baseline 的主要变化：

1. 选模权重更偏 Pixel-AP/F1
- `early_stop_w_pixel_ap: 0.25 -> 0.4` 见 [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json#L16)
- `early_stop_w_pixel_f1: 0.15 -> 0.2` 见 [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json#L18)

2. 训练损失轻微再平衡
- `train_loss_w_focal: 5.0 -> 4.5` 见 [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json#L76)
- `train_loss_w_smooth_l1: 1.0 -> 1.2` 见 [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json#L77)

3. guidance 略降
- `guidance_timestep_schedule_w_mid: 1.15 -> 1.1` 见 [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json#L82)
- `guidance_timestep_schedule_w_late: 0.95 -> 0.9` 见 [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json#L83)

4. residual guidance 幅度略降
- `single_path_residual_scale: 1.0 -> 0.9` 见 [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json#L72)

---

## 5. 关键量化结果（3类）

数据来源：

- baseline: [outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv)
- shortfix_v1: [outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule_shortfix_v1_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule_shortfix_v1_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv)
- mamba 对照: [outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv)
- paper 对照: [outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_irfweight/compare_current_vs_paper_3cls_classwise.csv](outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_irfweight/compare_current_vs_paper_3cls_classwise.csv)

### 5.1 baseline ATTN（latest mean）

- Image-AUROC: 95.300
- Pixel-AUROC: 92.600
- Image-AP: 96.833
- Pixel-AP: 58.200
- Image-F1: 92.367
- Pixel-F1: 56.600
- FPS: 21.812

### 5.2 shortfix_v1 ATTN（latest mean）

- Image-AUROC: 97.500
- Pixel-AUROC: 92.767
- Image-AP: 98.500
- Pixel-AP: 57.833
- Image-F1: 94.967
- Pixel-F1: 56.600
- FPS: 20.667

### 5.3 shortfix_v1 - baseline（latest mean delta）

- Image-AUROC: +2.200
- Pixel-AUROC: +0.167
- Image-AP: +1.667
- Pixel-AP: -0.367
- Image-F1: +2.600
- Pixel-F1: +0.000
- FPS: -1.145

解释：

- shortfix_v1 主要提升了图像级指标与稳定性。
- 像素级短板（特别是 Pixel-AP）未改善，甚至轻微回退。

### 5.4 与论文差距（mean）

#### baseline ATTN（best-vs-paper）

- Image-AUROC: -0.733
- Image-AP: -0.533
- Image-F1: -0.700
- Pixel-AUROC: -2.033
- Pixel-AP: -6.767
- Pixel-F1: -5.200

#### shortfix_v1 ATTN（best-vs-paper）

- Image-AUROC: +0.167
- Image-AP: +0.067
- Image-F1: -0.200
- Pixel-AUROC: -2.100
- Pixel-AP: -6.967
- Pixel-F1: -5.067

解释：

- Image-level 指标基本追平（甚至局部超 paper）。
- Pixel-AP/F1 仍有约 5 到 7 点缺口，属于当前 ATTN 链路的核心瓶颈。

---

## 6. 当前链路中其他路线的对照结论（简要）

### 6.1 Mamba tschedule

- Pixel 侧略强于 ATTN（尤其 Pixel-AP），但速度较慢。
- 在本任务目标（精度与速度共同约束）下，ATTN 仍更平衡。

### 6.2 Hybrid 路线（并联 Attention+Mamba）

- 原始 hybrid 退化明显。
- gateexpr（动态门控）较 hybrid_base 有明显回升，但仍未超过 ATTN 基线，且速度更慢。
- featdistill（多尺度特征蒸馏）本轮配置显著负增益。

---

## 7. 失败/退化实验归档（参考）

以下实验均按 3 类（carpet/screw/transistor）最新汇总均值，与 ATTN 基线
[outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv)
进行同口径对比。

### 7.1 明显退化（Pixel-AP 或 Pixel-F1 下降 >= 2.0）

| 实验 | 结果文件 | Image-AUROC | Pixel-AUROC | Image-AP | Pixel-AP | Image-F1 | Pixel-F1 | Eval-FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mamba_hybrid_unidir_singlepath_tschedule_featdistill` | [outputs_mamba_recon/metrics/ARGS=mamba_hybrid_unidir_singlepath_tschedule_featdistill/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=mamba_hybrid_unidir_singlepath_tschedule_featdistill/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv) | -9.167 | -1.700 | -4.500 | -12.500 | -7.033 | -9.700 | -6.688 |
| `mamba_low_unidir_singlepath_tschedule_realistic_synth` | [outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule_realistic_synth/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule_realistic_synth/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv) | -3.267 | -3.933 | -1.433 | -5.500 | -4.367 | -4.167 | -3.276 |
| `mamba_hybrid_unidir_singlepath_tschedule` | [outputs_mamba_recon/metrics/ARGS=mamba_hybrid_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=mamba_hybrid_unidir_singlepath_tschedule/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv) | -6.433 | -1.367 | -1.533 | -5.400 | -2.900 | -5.000 | -5.734 |
| `mamba_low_unidir_singlepath_tschedule_tune_objA` | [outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule_tune_objA/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule_tune_objA/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv) | -3.967 | -3.300 | -1.133 | -4.367 | -2.700 | -3.767 | -1.929 |

说明：表中数值均为“该实验均值 - ATTN 基线均值”的 delta，负值代表退化。

### 7.2 其他有代表性的失败或部分失败尝试

1. ATTN shortfix v1（选模权重与损失再平衡）
- 文件：
  [outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule_shortfix_v1_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=attn_unidir_singlepath_tschedule_shortfix_v1_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv)
- 结果：image-level 提升明显，但 Pixel-AP 为 -0.367、Pixel-F1 为 +0.000（未解决像素短板）

2. Hybrid gateexpr（动态门控）
- 文件：
  [outputs_mamba_recon/metrics/ARGS=mamba_hybrid_unidir_singlepath_tschedule_gateexpr/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=mamba_hybrid_unidir_singlepath_tschedule_gateexpr/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv)
- 结果：相对 hybrid_base 有回升，但相对 ATTN 基线仍有 Pixel-AP -0.900、Pixel-F1 -1.333 且 FPS -8.320

3. tune_objB（样本不完整，不纳入主结论）
- 文件：
  [outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule_tune_objB/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv](outputs_mamba_recon/metrics/ARGS=mamba_low_unidir_singlepath_tschedule_tune_objB/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv)
- 说明：当前仅有 2 类有效行（缺 transistor），不具备和 3 类主口径等价可比性。

---

## 8. 关键结论（可直接复述）

1. 目前“进步最大且综合最优”的确是 ATTN 主线。  
2. ATTN 改进链路已经把 image-level 指标推到接近/达到论文水平。  
3. 但 Pixel-AP / Pixel-F1 仍是硬短板，主要集中在 `transistor` 与 `carpet`。  
4. 仅靠选模权重修正无法追回论文像素精度上限（已由 oracle best 验证）。

---

## 9. 附：本次总结涉及的核心代码与配置引用

### 9.1 代码

- baseline attention UNet：
  - [models/Recon_subnetwork.py](models/Recon_subnetwork.py#L95)
  - [models/Recon_subnetwork.py](models/Recon_subnetwork.py#L220)
- 双路径扩散基线训练逻辑：
  - [models/DDPM.py](models/DDPM.py#L802)
  - [models/DDPM.py](models/DDPM.py#L910)
  - [models/DDPM.py](models/DDPM.py#L917)
  - [models/DDPM.py](models/DDPM.py#L929)
- 分段 guidance：
  - [models/DDPM.py](models/DDPM.py#L377)
- 选模分数与损失权重：
  - [train_mamba_recon.py](train_mamba_recon.py#L263)
  - [train_mamba_recon.py](train_mamba_recon.py#L501)

### 9.2 配置

- ATTN baseline：
  - [args/args_attn_unidir_singlepath_tschedule.json](args/args_attn_unidir_singlepath_tschedule.json)
- ATTN shortfix_v1（3类）：
  - [args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json](args/args_attn_unidir_singlepath_tschedule_shortfix_v1_3cls.json)

---

## 10. 备注

本文档以当前仓库内已落盘的 CSV/历史日志为准，结论可复现。
