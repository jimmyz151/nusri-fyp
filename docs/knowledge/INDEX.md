# docs/knowledge 索引

2026-12-14 建立。把 `keypoints` 与 `preprocess` 两个 worktree 的实验、负结果和机制分析并入 `zznet` 后，这里的文档负责回答「这条线试过什么、哪一步为什么停下、对当前主线的下一步意味着什么」。原始记录仍在 `experiments/` 与 `results/`，本目录只做归纳，不改写数字。

| 文档 | 内容 |
| --- | --- |
| [baseline-s.md](baseline-s.md) | zznet-S 主线：冻结基线、可靠性、集成诊断，即当前固定对照 |
| [baseline-b.md](baseline-b.md) | 历史 B 线（`zznet_baseline`，原 v4.5）：为什么被 S 取代，哪些结论仍有效 |
| [keypoints-line.md](keypoints-line.md) | 分割辅助关键点线 v1–v9.2，22 个实验 + 8 个探针的结论 |
| [preprocess-line.md](preprocess-line.md) | 前景锁定增强线，FG_LOCK 的结果与叫停原因 |
| [legacy-spnv2.md](legacy-spnv2.md) | SPNv2 的 UDP / ConvNeXt / SegROI / GTBBox 方向，只作历史 |

诊断快照（2026-12-14 v1 三 seed；2026-12-15 v1.1 seed 2025 重跑，见 §10）另见 [../diagnostics/README.md](../diagnostics/README.md)：对齐审计、固定压力集、S1 可见/背面/附件、S2 附件遮挡。阶段 3 对照与关闭方向见 [../history/TODO-zznet-S-stage3_261215.md](../history/TODO-zznet-S-stage3_261215.md)。

## 三条线的关系

```mermaid
flowchart LR
    SPNv2[SPNv2 方向<br/>已废案] --> SPNv3[SPNv3 ViT-B<br/>v1-v5]
    SPNv3 --> Bline[B 线 zznet_baseline<br/>lightbox 0.06139 / sunlamp 0.08228]
    Bline --> Pre[preprocess<br/>FG_LOCK 负结果]
    Bline --> Key[keypoints 分割辅助<br/>v1-v9.2 全负或持平]
    Bline --> Sline[S 线 ViT-S<br/>冻结对照]
    Key --> Sline
    Pre --> Sline
```

`zznet-S-baseline` 现在只用热图头、ViT-S/16、22.73M 参数；B 线与 keypoints 线都是 ViT-B/16，参数量远超方法线 ≤25M 预算，所以它们的成绩只能作经验，不能直接搬进主表。

## 用法

- 选方法：先读 [keypoints-line.md](keypoints-line.md) 与 [preprocess-line.md](preprocess-line.md) 的「已关闭」小节，避免重开已证否的路线。
- 读数字：每条结论只引用 `experiments/<类别>/<EXP>/metrics.csv` 或 `results/tables/<类别>/<EXP>/<域>/mean_performance.txt`。历史记录用 `model_best` 与 `final_pose`，S 主线用 `model_final` 与 `E_q*`。
- 路径：2026-12-14 之后所有实验、配置、结果都按类别分组，旧→新对照见 [../history/PATH-MAP_261214.md](../history/PATH-MAP_261214.md)。
