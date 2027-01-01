---
id: KB-04-000
title: 04_Diagnostics 诊断索引、结论与代码地图
category: 04_Diagnostics
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-31
audience: [human, agent]
tags: [diagnostics, failure-analysis, feature-analysis, illumination, statistics, code-map]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - src/tools/diagnostics/
  - results/diagnostics/
related:
  - 04_Diagnostics/alignment.md
  - 04_Diagnostics/s1-visibility.md
  - 04_Diagnostics/s2-attachment.md
  - 04_Diagnostics/near-side.md
  - 04_Diagnostics/illumination-d2.md
  - 04_Diagnostics/p7-patch-phase.md
  - 04_Diagnostics/p8-p10-p12.md
evidence_level: primary
---

# 04_Diagnostics 诊断索引、结论与代码地图

> 完整原始报告（§0–§14，含所有表格与命令）归档在 [10_Archive/diagnostics-full-report.md](../10_Archive/diagnostics-full-report.md)；本目录按主题重组为可检索笔记。诊断均为 no-training、只读/离线分析，不修改主表或评测协议。原始输出在 `results/diagnostics/`（不入库），只引用已落盘数字。

## 1. 一句话结论

1. **几何对齐不是误差来源**：裁剪—关键点—UDP 热图往返 `~1e-13 px`；CAE shift 造成训练纹理位移（v1 3.57 px → v1.1 0.18 px）但不是标签错位；分割 mask 与关键点全局对齐但边界距角点 7–10 px。
2. **尾部由实际遮挡主导**：全量干净 20.0% 点被射线遮挡，却贡献 `>10 px` 点的 51.7%；控制实际遮挡后，所谓“背面点”并无结构性退化（射线可见远−近仅 `+0.083 px`）；原 S1 点组标签有 batch bug，已更正。
3. **附件是自身定位的局部地标，不是竞争峰/身份线索**：S2 遮挡导致目标附件误差 +1.50 px（干净），但竞争响应比恒 ~0.003、身份混淆 0；压力下 F30 增量与附件遮挡无关（甚至机身遮挡更大）。S2 维持关闭。
4. **严重失效是压力下的多点共同失败**：近侧视（`depth_gap<0.02 m` / `edge_angle>=85°`）在 2,048 帧 `overexpose_shadow` 上 F30 风险比 ~3–5，全量干净几乎为 0；18/18（v1）与 23/27（v1.1 s2025）事件伴 J6 或多点大误差。
5. **解码/求解不是主因**：DARK 是改善项（0.65–0.80 px）；PnP 压力下失败为 0；误差来自 heatmap 定位与整体刚体位姿错误。
6. **模型机制线索**：P8 身份错配不是主瓶颈（clean PCK@10 99.24%）；P10 误差有强刚体结构（非刚体残差 35–50%），大误差更像整体错误刚体位姿；P12 末段 Block 10–12 在 `overexpose_shadow` 下与任务相关表征退化，但只作线索；P6 固定 Probe 可解码性随深度单调上升（clean PCK@10 39.5%→99.3%），Block 12 失败点约 24% 可被浅层补回但逐帧救援有限，逐点选层 Oracle 增益温和；P7 空间波动超出量化对照但姿态几乎不受影响。
7. **光照诊断**：P5 显示冻结 v1.1 在完整增强 + D2 下明显变差；D2-A 压力集好但干净合成/HIL Lightbox 退化；D2-B 三 seed Sunlamp 稳健改善但 Lightbox CI 含 0、干净合成退化；压力集不能预测 Sunlamp（记录为不一致）。
8. **Counterfactual Crop（2026-12-31）**：冻结 H seed 2025、Synthetic 全量五窗口诊断为情形 A。Primary `D_direction` 95% CI 全在 0 以下，`D_angle` CI 含 0；Toward 未表现出相对 Away / 正交方向的额外精度损失。不建议立即进入训练侧裁剪干预。

## 2. 主题笔记

| 文件 | 内容 |
| --- | --- |
| [alignment.md](alignment.md) | D1 对齐审计：crop/keypoint/UDP 往返、CAE 位移、分割标签、面点拓扑 |
| [s1-visibility.md](s1-visibility.md) | S1 可见性/遮挡复核：深度分组、ray occlusion、标签 bug 纠正、`attw` 撤回 |
| [s2-attachment.md](s2-attachment.md) | S2 附件遮挡/身份：竞争峰、对称伙伴、F30、关闭判据 |
| [near-side.md](near-side.md) | 近侧视失效：2,048 帧压力复核、grazing、J6 共现 |
| [illumination-d2.md](illumination-d2.md) | D2-A/B audit、P5 illumination sensitivity、独立压力集、post-training stress、surface-aligned recheck |
| [p1-p5.md](p1-p5.md) | P1 四旋转 TTA、P2 ensemble、P3 DeepAugment latent、P4 distillability、P5 illumination |
| [p7-patch-phase.md](p7-patch-phase.md) | P7 patch-phase / heatmap phase spatial sensitivity |
| [p8-p10-p12.md](p8-p10-p12.md) | P8 identity、P10 rigidity、P12 layer stability |
| [p6-design.md](p6-design.md) | P6 逐层 decodability：可解码性随深度单调上升，深层近完全可解码；Block 12 失败点约 24% 可被浅层补回、逐帧救援有限、Oracle 增益温和 |
| [k1-diagnostics.md](k1-diagnostics.md) | K1 teacher/student precheck、lambda sensitivity（训练前诊断） |
| [training-efficiency.md](training-efficiency.md) | 2026-12-30 训练耗时审计、效率开关无数据验证、未完成计时作业 |
| [midgeom-counterfactual-crop.md](midgeom-counterfactual-crop.md) | 2026-12-31 MiDGeom-H 竞争姿态反事实裁剪机制诊断，情形 A |

## 3. 诊断代码地图（统一在 `src/tools/diagnostics/`）

| 脚本 | 作用 | 相关笔记 |
| --- | --- | --- |
| `diag_lib.py` | shared helpers：crop/projection、visibility、part mapping、fixed stress、peak decode、model load | 全部 |
| `diag_p_common.py` | P1–P5 shared helpers（bootstrap/McNemar/heatmap eval） | p1-p5 |
| `diag_p81012_common.py` | P8/P10/P12 shared helpers | p8-p10-p12 |
| `diag_align.py` | D1 alignment & face topology | alignment |
| `diag_stress.py` | freeze 512-frame stress manifest | speed-plus |
| `diag_s1_existing.py` / `diag_s1.py` / `diag_s1_recheck.py` | S1 all-clean `.mat` / fixed stress / ray-occlusion recheck | s1-visibility |
| `diag_s2.py` | S2 occlusion identity | s2-attachment |
| `diag_nearside.py` | near-side clean + 2048 stress | near-side |
| `diag_report.py` | collect JSON into markdown tables | all |
| `audit_spnv3.py` | SPEED+ labels / saved results read-only consistency checks（core tools 共享） | speed-plus / benchmarks |
| `audit_consistency.py` | C1/C2 purity coverage audit | p1-p5 / closed-directions |
| `audit_d2.py` | D2-A/B offline audit | illumination-d2 |
| `diag_p5_illumination.py` | P5 frozen-model illumination sensitivity | illumination-d2 / p1-p5 |
| `diag_d2_stress.py` | D2 independent stress set + two-set eval | illumination-d2 |
| `diag_d2_surface_stress.py` | surface-aligned stress re-examination | illumination-d2 |
| `diag_k1_precheck.py` / `diag_k1_lambda.py` | K1 teacher reliability / lambda sensitivity | k1-diagnostics |
| `diag_p1_rotation.py` / `diag_p2_ensemble.py` / `diag_p3_deepaugment.py` / `diag_p4_distill.py` | P1–P4 | p1-p5 |
| `diag_p6_probe.py` | P6 逐层 decodability probe（已执行，2026-12-19） | p6-design |
| `diag_p7_patch_phase.py` | P7 patch-phase | p7-patch-phase |
| `diag_p8_identity.py` / `diag_p8_tables.py` | P8 identity tables | p8-p10-p12 |
| `diag_p10_rigidity.py` | P10 rigidity decomposition | p8-p10-p12 |
| `diag_p12_layers.py` | P12 layer stability | p8-p10-p12 |
| `probe_feature_mirror.py` / `probe_style_mechanism.py` / `probe_gap_p123.py` | historical B/SPNv3 probes | `05_Experiments/probes.md` |
| `verify_middle_geometry.py` | MidGeom-A/B 无数据工程自检 | `06_Hypotheses/middle-geometry-supervision.md` |
| `audit_training_time.py` | 只读审计已完成训练日志的墙钟 / ms/batch / 验证耗时 | training-efficiency |
| `verify_training_efficiency.py` | MiDGeom-H 训练效率开关无数据验证 | training-efficiency |
| `diag_midgeom_counterfactual_crop.py` | MiDGeom-H 五窗口反事实裁剪机制诊断 | midgeom-counterfactual-crop |

> 2026-12-30 工作树以 `zznet_v2.2` 为基线后，已测探索臂的 `verify_*.py` 随实现代码移出当前树；结论仍在对应假设页与 `current-state.md`。

> 运行命令的环境统一见 `08_Protocol/server-and-tensorboard.md` §1；脚本已迁移到 `src/tools/diagnostics/`，旧文档中的 `src/tools/<name>.py` 路径已失效，统一使用 `src/tools/diagnostics/<name>.py`。

## 4. 复现入口（示例）

```bash
cd /opt/data/private/zznet
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
# 其余环境变量见 08_Protocol/server-and-tensorboard.md §1
$PY src/tools/diagnostics/diag_align.py --frames 200 --device cuda:0
$PY src/tools/diagnostics/diag_stress.py build --frames 512
for s in 2025 2026 2027; do $PY src/tools/diagnostics/diag_s1.py --seed $s --device cuda:0; done
for s in 2025 2026 2027; do $PY src/tools/diagnostics/diag_s1.py --stage paired --seed $s; done
for s in 2025 2026 2027; do $PY src/tools/diagnostics/diag_s2.py --seed $s --device cuda:0; done
$PY src/tools/diagnostics/diag_nearside.py clean --seeds 2025 2026 2027
$PY src/tools/diagnostics/diag_nearside.py manifest --frames 2048 --manifest-seed 20261215
CUDA_VISIBLE_DEVICES=1 $PY src/tools/diagnostics/diag_nearside.py stress --seeds 2025 2026 2027 \
  --condition overexpose_shadow --frames 2048 --batch-frames 8 --device cuda:0
```

## 5. 诊断边界

- 诊断使用 frozen weights 与 synthetic validation/stress；不读 HIL/SHIRT（除历史 B 线 probe 注释）；不改评测协议、不产出主表数字。
- Stress sets 不再有否决权；不得用于选权重/种子/阈值；不得为优化人工高光/阴影分布而开发。
- 所有相关性/归因（如 P12 特征漂移 vs 误差）只能作机制线索，不能当因果。
- S1 原 2026-12-14 结论（“背面退化/L2 转向附件”）已被 `s1-visibility.md` 与 [diagnostics-full-report.md](../10_Archive/diagnostics-full-report.md) §9 撤回；引用时以复核结果为准。
