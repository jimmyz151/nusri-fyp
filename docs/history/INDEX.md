# docs/history 索引

2026-12-13 起，baseline 复现主线是 **zznet-S-baseline**（ViT-S/16，目标追平表 8 的 SPNv3-S）。本目录保存被主线取代的 B 线与旧 S 复现材料，以及现行 TODO / review 的完整版存档；只读，不作为验收依据。

| 路径 | 内容 | 状态 |
| --- | --- | --- |
| `TODO-SPNv3-S_261213.md` | SPNv3-S 复现阶段的服务器计划与预检记录 | 存档，已被 [TODO.md](../../TODO.md) 取代 |
| `TODO-SPNv3-B_261213.md` | SPNv3-B 线的服务器计划 | 存档，已结项 |
| `review-SPNv3-B.md` | B 线代码审查与历史指标 | 存档，只作经验参考 |
| `review-zznet-S-full_261213.md` | zznet-S 代码审查的完整版（详细证据与推导） | 存档，精简版见 [review.md](../../review.md) |
| `TODO-zznet-S-full_261213.md` | zznet-S 计划的完整记录（含预检、日志、归因细节） | 存档，精简版见 [TODO.md](../../TODO.md) |
| `README-B-line_261213.md` | B 线与 SPNv2 的完整成绩表、结论和历史分支 | 存档，README 已只保留 S 主线 |
| `r2_261213_manifest.txt` | 2026-12-13 r2 归档的代码锁定记录 | 存档 |
| `configs/` | 旧实验 YAML：B 模板、`zznet_baseline`、SPNv2/SPNv3 历史配置、探针配置 | 只读快照 |

以下材料不在本目录，但仍属历史记录：

| 路径 | 内容 |
| --- | --- |
| `experiments/` | 每次运行的 `config.yaml`、`metrics.csv`、`notes.md`，含 B 线与 SPNv2 历史 |
| `experiments/probes/` | 探针结论与证据数字 |

## configs 归档对照

`docs/history/configs/<name>.yaml` 对应原来的 `configs/<name>.yaml`。迁移时未改内容，因此：

- `experiments/zznet_baseline/notes.md` 里的 `configs/zznet_baseline.yaml` 现位于 `docs/history/configs/zznet_baseline.yaml`。
- `experiments/SPNv3_baseline_*/notes.md` 里的同名路径同样平移。
- 旧配置里的 `MODEL.BACKBONE.NAME`（`efficientdet_d*`、`convnext_bifpn`）和 EfficientPose / segmentation 头在代码清理后不再可运行。B 线权重不再保证重放，分数只保留在上表和历史结果文件里。
- 活跃配置只有 `configs/zznet-S-baseline.yaml`（主线）和 `configs/SPNv3_S_baseline_v1_261213.yaml`（旧 S 复现快照，不是主线）。
