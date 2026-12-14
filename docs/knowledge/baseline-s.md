# baseline_s · zznet-S 主线（冻结对照）

2026-12-14 · 三 seed 复现结项。记录 [experiments/baseline_s/zznet-S_baseline_v1_261213/](../../experiments/baseline_s/zznet-S_baseline_v1_261213/)，逐帧结果 [results/tables/baseline_s/](../../results/tables/baseline_s/)，配置 [configs/active/zznet-S-baseline.yaml](../../configs/active/zznet-S-baseline.yaml)。

## 配方

| 组件 | 取值 |
| --- | --- |
| 骨干 | DeiT III ViT-S/16，IN-22K→IN-1K 224 权重，448 前向，28×28 token |
| 解码头 | ViTPose 风格，k4 / stride 2 / pad 1，128 mid，LayerNorm + GELU，1×1 输出 |
| 热图 | 11×112×112，σ=2，UDP 编码，DARK 亚像素 |
| 输入 | 448×448 keypoint RoI，训练 1–1.5× + 中心抖动 10%，测试 1.2× |
| 参数 | 22,725,003（骨干 21,674,496 + 头 1,050,507）|
| 训练 | AdamW 1e-3 / wd 1e-4 / ε 1e-4，warmup 1 + cosine，30 轮，batch 32，BF16 |
| 推理 | strict spnv3：全峰值 + UDP/DARK + plain EPnP，不筛点不拒识 |

## 三 seed 结果（`model_final`，strict spnv3，reject 0）

取 `results/tables/baseline_s/<EXP>/<域>/mean_performance.txt`。数值与 `zznet_s.py report` 输出一致。

| 域 | n | E_q* [deg] | E_t* | E_pose* | fail30 | 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | 3.088 ± 0.106 | 0.01758 | 0.0715 ± 0.0029 | 0.964% | 1.39° |
| sunlamp | 2,791 | 4.062 ± 0.090 | 0.02070 | 0.0916 ± 0.0003 | 1.433% | 2.06° |
| synthetic（诊断） | 11,994 | 0.601 ± 0.005 | 0.00405 | 0.0145 | — | — |

逐 seed E_q*：lightbox 3.0934 / 2.9553 / 3.2151，sunlamp 4.1879 / 4.0089 / 3.9881，synthetic 0.6083 / 0.5963 / 0.5985（2025 / 2026 / 2027）。

论文表 8 对照：lightbox 3.044（+1.44%，t=+0.72，统计不可分），sunlamp 4.371（−7.1%，t=−6.0，优于论文）。跨 seed std 0.106 / 0.090，小于论文的 0.234 / 0.314。

## 可靠性

- 尾部主导均值：`>10°` 帧占 3.86% / 3.75%，却贡献 42.1% / 40.9% 的 E_q；中位数只有 1.39° / 2.06°。
- 三 seed 合并后 `>30°` 占比 0.964% / 1.433%，`>150°` 帧为 10/15/12 与 11/10/7。
- 热点结论：88.72% / 91.67% 的严重失败帧同时有 6 个以上点误差 >10 px，但出现多点失误的帧里只有 17.60% / 12.87% 演变为严重失败。逐帧计数见 [IDEAS.md §1](../../IDEAS.md)。

## 集成（只作诊断，不进表 8）

三 seed 热图平均 `run_s ensemble --execute`：lightbox 2.816（−8.8%），sunlamp 3.725（−8.3%），E_pose 0.06528 / 0.08430。记录在 `experiments/baseline_s/zznet-S_baseline_v1_261213/`，结果目录 `..._ensdiag`。

## 已关闭的假设

| 假设 | 结论 |
| --- | --- |
| 单 seed 噪声 | 跨 seed std 0.106 / 0.090，均值稳定 |
| 径向精度不足 | GT RoI 下平移 98.8% 落径向，E_t 不作独立判据 |
| 裁剪尺度 / 仿射错误 | `VAL_K` 在 spnv3 下硬锁 1.2，与论文一致 |
| deconv bias、AdamW ε 拉近论文 | 分别 −0.037°、+0.114°，均 ≤1σ，需几十个 seed 才能分辨 |

## 用法

- 新方法都要和这张表比：`E_q*` 与 fail30 是主判据，`E_t*` / `E_pose*` 并列。
- 参数上限 25M、单次前向、11 点、原解码与原解算；辅助头必须在推理时移除。
- 权重 `checkpoints/zznet-S_baseline_v1_261213_seed{2025,2026,2027}/model_final.pth.tar`；独立封存副本见 `/opt/data/private/zznet-baseline/`。
