# preprocess-line · 前景锁定增强（2026-12-03 → 12-04）

从 `preprocess` worktree 并入，原分支 `preprocess`（commit `d6cc05a`）。只有一个训练：`zznet_preprocess_v1_fgstyle_261203`。记录 [experiments/line_preprocess/zznet_preprocess_v1_fgstyle_261203/](../../experiments/line_preprocess/zznet_preprocess_v1_fgstyle_261203/)，配置 [configs/archive/line_preprocess/](../../configs/archive/line_preprocess/)，结果 [results/tables/line_preprocess/](../../results/tables/line_preprocess/)，训练日志 `logs/zznet_preprocess_v1_fgstyle_261203/`。权重未复制；原 worktree 已于 2026-12-14 删除，重评需重训。

## 假设

B 线默认配方在 448 紧裁剪上做 DeepAugment、风格化、RandConv、RandAugment-5。若这些扰动把背景纹路也改掉，网络可能学到与航天器无关的线索。因此用二值前景掩码把上述增强限制在轮廓内（`AUGMENT.FG_LOCK True`），轮廓外保持同一次 RoI 裁剪的原图像素：不换随机背景、不加分割头、不改推理。

配方其它部分与 `zznet_baseline`（原 v4.5，ViT-B/16）完全一致：AdamW 1e-3 / wd 1e-4 / ε 1e-4，30 轮，batch 32，bf16，strict spnv3。单 seed 2025。

## 结果

只跑过 lightbox。`results/tables/line_preprocess/zznet_preprocess_v1_fgstyle_261203/lightbox/`，n=6740，reject 0。

| 域 | E_q* [deg] | E_t* | E_pose* | fail30 | n |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightbox | 28.88738 | 0.14863 | 0.65279 | 26.62% | 6740 |
| sunlamp | missing | missing | missing | missing | missing |
| synthetic | missing | missing | missing | missing | missing |

对照 B 线默认 lightbox E_pose 0.06139，本次 0.65279，恶化约 10 倍；中位角误差 8.39°。`fail30` 由 `per_sample_performance.mat` 的原始角误差重算。

## 结论

- 负结果。把增强锁进轮廓，等于让网络只在航天器内部做外观扰动，跨域需要的纹理多样性被削掉，lightbox 直接崩坏。
- 训练期合成验证末轮 final_pose 0.02 rad，没有预示这个崩坏；只看合成验证会误判。
- FG_LOCK 方向结项，不进默认配方。单 seed、单域，只作经验参考。
- 值得带走的一条：真实域性能与合成验证的相关性很弱，任何增强改动必须先在固定合成压力集上确认机制，再一次性报 HIL，不能靠合成验证选增强。

## 相关

- 增强顺序与各开关含义见 [baseline-b.md](baseline-b.md) 与 `src/utils/style_pipeline.py`。
- 前景掩码本身（`mask_sets/binary_mask`）在 S 线里没有用于训练，只有这条线试过；[IDEAS.md](../../IDEAS.md) 的 M0（二值前景辅助监督）与此不同：M0 是加监督头，这里是限制增强作用域。
