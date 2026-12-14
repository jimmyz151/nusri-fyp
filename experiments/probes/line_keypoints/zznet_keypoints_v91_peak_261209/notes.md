# zznet_keypoints_v91_peak_261209

- 配置：`configs/zznet_keypoints_v9_dinosurf_261208.yaml`
- 日期：2026-12-09
- 权重：`checkpoints/zznet_keypoints_v9_dinosurf_261208/model_final.pth.tar`
- 阶：无训练。`synthetic/labels/validation.csv` 的 linspace 400/11994。干净、gamma=2 暗化、中心 112 像素涂白。
- 对照是干净视图。解码是全峰 UDP，分数不是三域全量测试。证据在 `metrics.csv`。

## 指标

干净平方误差份额：near 0.7196（4375），window 0.2000（22），missing 0.0804（3），rerank 0，mirror 0。Top-1 中位数 0.8548 px，子集 eR 均值 0.3724°。
暗化：near 0.7093，window 0.1803，missing 0.0925（4），rerank 0.0179（1），mirror 0。eR 均值 0.4030°。
涂白：missing 0.8147（115），near 0.0714，window 0.0752，rerank 0.0387（16），mirror 0。eR 均值 1.4449°。白块内 230 点占平方误差 0.3222。

## 结论

- 证据不足，不启动 v9.1.1 或 v9.1.2。干净合成帧的平方误差在 8 个 RoI 像素以内。
- 涂白才出现缺峰；Top-3 只收回 16 点，镜像类为 0。这是源域子集，不是 lightbox/sunlamp。
