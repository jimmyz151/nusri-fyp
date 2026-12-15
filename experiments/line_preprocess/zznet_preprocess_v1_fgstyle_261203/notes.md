# zznet_preprocess_v1_fgstyle_261203

- 来源：`preprocess` 分支（原 worktree `d6cc05a`），2026-12-03 → 12-04 训练，本次并入 `zznet` 归档。
- 配方：`zznet_baseline`（原 v4.5，ViT-B/16）唯一变量 `AUGMENT.FG_LOCK True`。二值前景掩码把 DeepAugment / 风格化 / RandConv / RandAugment-5 限制在轮廓内，轮廓外保持原图像素；推理仍 strict spnv3。
- 协议：A（GT RoI）+ 标准解算（11 点全用、UDP/DARK、plain EPnP，不筛点不拒识）。权重 `model_final.pth.tar` 未复制进本仓库；原 `preprocess` worktree 已于 2026-12-14 删除，重评需重训。
- 种子 2025。训练 30 轮，1498 batch/轮，174.7 ms/batch；末轮合成验证 final_pose 0.02 rad。

## 指标

只跑过 lightbox，取自 `results/tables/line_preprocess/zznet_preprocess_v1_fgstyle_261203/lightbox/`（n=6740）；fail30 由 `per_sample_performance.mat` 的原始角误差重算。

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 28.88738 | 0.14863 | 0.65279 | 26.62% | 0 | 6740 |
| sunlamp | missing | missing | missing | missing | missing | missing |
| synthetic | missing | missing | missing | missing | missing | missing |

## 结论

- 负结果。对照 v4.5 的 lightbox E_pose 0.06139，本次 0.65279，恶化约 10 倍；中位角误差 8.39°，均值几乎全部由尾部撑起。
- 把增强锁在轮廓内破坏了跨域需要的纹理扰动，末轮合成验证 0.02 rad 没有预示这一崩坏。
- FG_LOCK 方向结项，不并入基线。只测一个域、单 seed，只作经验参考，不与 S 主线三 seed 口径混用。
