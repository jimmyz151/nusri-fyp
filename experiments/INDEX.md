# experiments 目录分类

2026-12-14 起按线路分组。`EXP_NAME` 决定它落在哪个子目录，规则写在 [src/utils/experiment_paths.py](../src/utils/experiment_paths.py) 的 `category_of()`：

| 目录 | `EXP_NAME` 前缀 | 内容 | 数量 |
| --- | --- | --- | ---: |
| `baseline_s/` | `zznet-S_` | 冻结基线对照、方法线简单对照、v1.1 三 seed 与 Stage 4 臂 | 19 |
| `baseline_b/` | `zznet_baseline` | 历史 ViT-B 线（原 v4.5）；14 个历史单变量对照记录在 configs/archive 与历史 review | 1 |
| `legacy_spnv2/` | `SPNv2_` | SPNv2 方向，只作历史 | 9 |
| `legacy_spnv3/` | `SPNv3_` | SPNv3 各版本 | 13 |
| `reference/` | `official_offline` | 官方离线权重参照 | 1 |
| `line_keypoints/` | `zznet_keypoints_` | 分割辅助关键点线，2026-12-14 并入 | 22 |
| `line_preprocess/` | `zznet_preprocess_` | 前景锁定增强线，2026-12-14 并入 | 1 |
| `probes/baseline_s/` | `zznet_probe_` | S 线诊断探针 | 7 |
| `probes/line_keypoints/` | `zznet_keypoints_`、`seg_ap_` | 分割线探针 | 8 |
| `probes/legacy_spnv3/` | 其它 | SPNv2/SPNv3 时期探针 | 13 |

规范与写入规则见 [AGENTS.md](AGENTS.md)。每条线路的经验归纳见 [../docs/zznet-knowledge/05_Experiments/README.md](../docs/zznet-knowledge/05_Experiments/README.md)（旧版英文入口：[../docs/knowledge/INDEX.md](../docs/knowledge/INDEX.md)），旧→新路径对照见 [../docs/history/PATH-MAP_261214.md](../docs/history/PATH-MAP_261214.md)。

## 注意

- 新建实验必须用新的 `EXP_NAME`；目录已存在就拒绝。分类由名称前缀决定，不要手工放进别的线路。
- 归类不改变任何历史内容：`config.yaml`、`metrics.csv`、`notes.md` 原样搬运，路径变化只由上面的对照表解释。
- `line_keypoints/` 的 22 个实验与 `line_preprocess/` 的权重均未保留（两个原 worktree 已于 2026-12-14 删除）；本仓库只保存记录与结果，重评需重训。
