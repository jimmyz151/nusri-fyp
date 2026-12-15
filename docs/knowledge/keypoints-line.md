# keypoints-line · 分割辅助关键点（2026-12-03 → 12-10）

从 `keypoints` worktree 并入，原分支 `keypoints`（commit `d6cc05a`）。22 个模型实验 + 8 个独有探针。记录 [experiments/line_keypoints/](../../experiments/line_keypoints/)，配置 [configs/archive/line_keypoints/](../../configs/archive/line_keypoints/)，逐帧结果 [results/tables/line_keypoints/](../../results/tables/line_keypoints/)。权重与源码未复制；原 worktree 已于 2026-12-14 删除（含 121M 快照 zip），本仓库只保留记录、配置与结果，重跑该线需按归档配置重写对应实现并重训。

**前提**：这条线全部用 ViT-B/16（约 86M），超出方法线 ≤25M 预算，因此它的分数只用于判定「某个机制有没有信号」，不能直接进 S 主表。所有实验都是单 seed，且只在 synthetic 训练，评测协议 strict spnv3。

对照基准是 B 线默认 `zznet_baseline`（[experiments/baseline_b/zznet_baseline](../../experiments/baseline_b/zznet_baseline/)）：lightbox 0.06139 / sunlamp 0.08228 / synthetic 0.01062。

## 版本梯子

`final_pose`，取自各自 `metrics.csv` 的 `final,final_pose` 行。

| 实验 | 相对上一版的主变量 | lightbox | sunlamp | synthetic | 状态 |
| --- | --- | ---: | ---: | ---: | --- |
| v1_partseg | 加 6 类部件分割辅助头（factor 0.1） | 0.06314 | missing | missing | 只测 lightbox |
| v2_surfaces | 换 7 类面级标签 | 0.06180 | 0.08393 | 0.01020 | 起点 |
| v2.1_segfeat | 表面特征零初始化相加进热图头 | 0.06264 | 0.08759 | 0.01018 | 负，结项 |
| v2.2_pair | 关键点对表面特征交叉注意力 | 0.06450 | 0.08259 | 0.01018 | 负，结项 |
| v3_uniformce | 类别权重 uniform | 0.06260 | 0.08669 | 0.01015 | 对照 |
| v4_sqrtce | 类别权重 sqrt | 0.06231 | 0.08186 | 0.01005 | 对照 |
| v5_boundary | 只监督面边界 + inverse 权重 | 0.06283 | **0.08009** | 0.01036 | sunlamp 最好，lightbox 变差 |
| v5.1_band2 | 边界再膨胀 2 px | 0.06251 | 0.08193 | 0.01020 | 负，结项 |
| v5.2_loss1 | 分割损失 0.1 → 1.0 | 0.06282 | 0.08729 | 0.01002 | 负，结项 |
| v6_dist | 镜像位置排序项，只用距离门控（δ=p01=0.4193，λ=31.731） | 0.06922 | 0.10334 | 0.01311 | 负 |
| v6_layout | 排序权重再乘部件/表面总变差，α=1.844 | 0.06504 | 0.10125 | 0.01405 | 负 |
| v7_conv | 第 8 层卷积残差 | 0.07275 | 0.09211 | 0.01057 | 负，结项 |
| v7.1_boundary | 第 8 层加边界监督 | 0.07008 | 0.09254 | 0.01070 | 负，结项 |
| v9_dinouni | DINOv3 ViT-B 骨干 + 一致性采样 uniform | 0.06128 | 0.08415 | 0.00973 | 参考臂 |
| v9_dinosurf | 只改一致性采样为 surface | **0.05902** | 0.08254 | 0.00974 | lightbox 最好（第 29 轮）|
| v9_dinosurf_e30 | 同上，第 30 轮同轮对照 | 0.06035 | 0.08152 | 0.00965 | 与 dinouni 同轮比更优 |
| v9_dinosurf_save20 | 20–30 轮逐 epoch 阶梯 | 见 `epoch_ladder.csv` | 同左 | — | 只用于事后选模 |
| v9_hmap | 关闭一致性，骨干 LR 1e-4 | 0.12585 | 0.12310 | 0.01330 | 负 |
| v9_surf | 打开一致性，骨干 LR 1e-4 | 0.11284 | 0.11471 | 0.01315 | 负 |
| v9.1.1_lora16 | 全量微调换冻结底座 LoRA r16 | 0.18167 | 0.15254 | 0.01576 | 负，结项 |
| v9.1.2_lora3e4 | LoRA r16，峰值学习率 3e-4 | 0.23310 | 0.21075 | 0.02382 | 负 |
| v9.2.1_bb5e4 | 骨干 LR 5e-4 | 0.10548 | 0.12301 | 0.01202 | 负 |
| v9.2_dinos16 | DINOv3 ViT-S/16 | 记录合并时源目录已被清理，只剩配置 | missing | missing | missing |

`v9_dinosurf_save20` 的阶梯里最好的是第 25 轮 lightbox 0.05991，第 30 轮 0.06172。按真实域挑 epoch 违反选择规则，这里只把它记成「不可用证据」，不据此报告。

## 探针结论

记录在 [experiments/probes/line_keypoints/](../../experiments/probes/line_keypoints/)：

| 探针 | 结论 |
| --- | --- |
| seg_ap_paper_261208 | GT 框裁剪下分割 AP 87.84 / 84.29（lightbox / sunlamp），说明分割头本身没问题 |
| seg_ap_fullframe_261208 | 整图口径掉到 30.47 / 19.81，紧裁剪训练的分割头不能直接当全图分割用 |
| zznet_keypoints_v6_delta_261207 | δ 取合成全量峰差 p01 = 0.4193，120/11991 帧低于 δ；δ、λ 只来自合成域 |
| zznet_keypoints_v6_gate_261207 | 布局门控 α=1.844（<5），点对上有区分力，但不足以保证位姿收益 |
| zznet_keypoints_v8_layprior_261208 | 负：预测布局在大误差点上更近的次数不到一半，融合还让准确点多出 4–9 px |
| zznet_keypoints_v91_hilcf_261209 | 失败帧约 6 个点同时没有 8 px 内候选；把窗内点换成 GT 只救回 4/62 与 1/38 |
| zznet_keypoints_v91_peak_261209 | 干净合成帧误差在 8 px 内；只有涂白才出现缺峰，Top-3 只收回 16 点 |
| zznet_keypoints_v91_resid_261209 | 负：局部热图 + RGB 小块读不出能改善真实域姿态的修正方向 |

## 已关闭的路线（对 S 线最重要）

| 路线 | 证据 | 对 [IDEAS.md](../../IDEAS.md) 的含义 |
| --- | --- | --- |
| 表面/部件语义辅助监督（普通分割、面级、部件级、双任务） | v1–v5.2 全部没有翻过 B 线默认；最好只有 sunlamp 单项 0.08009 | 对应 MF / MP / MFP：普通多任务正则化不足以改善跨域定位，别再单独重开 |
| 表面特征融合（相加 / 关键点对交叉注意力） | v2.1 +0.00084 lightbox、v2.2 +0.00270 lightbox | S3「推理内部保留预测区域」的轻量前置已经失败 |
| 结构/布局先验做排序或粗热图 | v6_dist、v6_layout、v8 layprior 全部退化 | S1 与 N3 需要新的可证伪形式，不能只改排序权重 |
| 镜像峰重排与单点投票 | hilcf：失败帧平均只有 1.69–1.79 个近候选，GT 选峰后仍剩 35/19 张 >30° | K1 的前提（正确峰仍在）在 B 线部分帧不成立，必须先做合成压力集诊断 |
| 局部高分辨率精修（小头） | v91_resid：B 55186 参数、C 45848，合成与真实都没有稳定收益 | A1 类「只看局部窗口」的修正不成立 |
| 换骨干（DINOv3 ViT-B / ViT-S、ConvNeXt） | DINOv3 最好 0.05902 也只与 B 线同量级，低骨干 LR 直接崩 | 不是方法线方向；≤25M 预算下更不值得 |
| 冻结底座 + LoRA 替换全量微调 | v9.1.1 0.18167、v9.1.2 0.23310 | 彻底否掉：冻结底座在跨域上严重退化 |

## 仍然有用的资产

- `zznet_keypoints_v*` 配置留在 `configs/archive/line_keypoints/`，可直接复现配方；分割辅助头与表面/部件标签的加载代码只在原 `keypoints/src`（`partseg.py`、`segmentation.py`、`mirror_pair.py`、`mirror_rank.py`、`surface_consistency.py`、`lora.py` 等），未并入本仓库，已随 worktree 于 2026-12-14 删除，重跑需按配置重写。
- 8 个探针的判定口径（R@1/R@3、J6、F30、窗内像素、GT 选峰上界）写入 [IDEAS.md §2](../../IDEAS.md)，S 线诊断沿用。
- `epoch_ladder.csv` 提供了「同配方不同 epoch 的真实域波动」样本，可用来估 seed/epoch 噪声下限。
