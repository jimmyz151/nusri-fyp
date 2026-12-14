# audit_p0p1_261129

- 日期：2026-11-29
- 对象/子集：SPNv3-B v3 三 seed（2021/2026/2027）及 ens3；严格 spnv3 全量（lightbox 6,740 / sunlamp 2,791 / synthetic 11,994）。

## 指标

- lightbox：eR 2.6788°，final_pose 0.06175（keypoint-RoI）。
- sunlamp：eR 3.6732°，final_pose 0.08483。
- synthetic：eR 0.4656°，final_pose 0.01137。
- reject = 0；无 NaN / PnP failure。
- 三 seed lightbox eR>90 失败样本 24/25/26；交集 12、并集 40（Jaccard 0.30）。
- EPnP GT 回环 eR 均值 0.0387°；解码器抛物线 vs UDP-0.25 的 eR 均值差 +0.0095°。
- GT-bbox 框口径对照：eR 3.1455°、final_pose 0.0771（keypoint 框更优）。

## 结论

- 失败机制系统性（共享弱光/镜像竞争区域），但阈值穿越随机，事后选峰不可修复。
- 解码非 UDP 但影响 <0.02°；EPnP 与集成均非跨域差距来源。
- 与论文对比最大偏离是 keypoint-extent RoI，而非 GT bbox。
