# style_mechanism

- 日期：目录名未带日期。
- 对象：无训练风格/顺序探针。lightbox flip-union n=9，v3 n=1，synthetic n=5。eR 为度。

## 证据

- 顺序，union：clean 80.547（≥170 为 0）；style_only 91.814（0）；style_then_aug 95.139（1）；aug_then_style 120.755（2）。synthetic 均值 0.423–0.938。
- alpha，union：clean 80.547（0）；a0.25 120.560（2）；a0.50 131.325（5）；a0.75 142.956（4）；a1.00 123.399（1）。synthetic 均值 0.460–0.565。
- deepaug，union：clean 80.547（0）；deepaug_only 136.031（4）；style_only 117.755（2）；deepaug_then_style 121.732（1）；style_then_deepaug 99.633（1）。synthetic 均值 0.469–0.741。
- v3 只有 1 张，eR 从 2.562 到 155.037，不单列作结论。

## 结论

- 反向：n=9 的 flip-union 上，风格、增强顺序和 DeepAug 的 eR 均值都高于 clean。
- 合成子集始终 <1°。样本太少，不足以改训练配方。
