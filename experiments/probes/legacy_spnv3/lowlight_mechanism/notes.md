# lowlight_mechanism

- 日期：目录名未带日期。
- 对象：无训练亮度/对比度编辑。lightbox 600 张、synthetic 300 张，各 5 个条件。

## 证据

- lightbox eR 均值：clean 3.874°（中位 1.273，≥170° 为 4），adaptive_a1 4.769°（2），fixed_gamma_1.5 3.569°（2），fixed_gamma_2.0 3.910°（2），contrast_only 3.822°（2）。
- lightbox 峰值归属：own 0.963–0.974，mirror ≤0.008，other ≤0.029。
- synthetic eR 均值 0.448–0.532°，≥170° 为 0；own 0.998，mirror 0.000。
- 各条件的 crop_mean 列相同（lightbox 0.232，synthetic 0.194），不能当作亮度已被改写的证据。

## 结论

- 反向：这些编辑没有在该子集上制造镜像峰，lightbox eR 均值仍在 3.569–4.769°。
- 不足以据此改训练。只能说明这一组编辑不是这 600 张上的失败来源。
