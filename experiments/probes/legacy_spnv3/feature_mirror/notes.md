# feature_mirror

- 日期：目录名未带日期。
- 对象：v3 ViT 在 11 个 GT 关键点上的镜像对中心化余弦。对照是距离匹配的非镜像对。

## 证据

- `feature_mirror_union.csv`：flip_v3 n=5，margin +0.2173，sim_mirror +0.1139，rank_mean 3.650。
- flip_union n=21，margin +0.4079，sim_mirror +0.2773，rank_mean 1.946，rank1 0.554。
- matched_control n=130，margin +0.0401；nonflip n=50，margin +0.0303；synthetic n=100，margin +0.0343。
- `feature_mirror_145.csv` 的 v3 n=5 margin 同为 +0.2173；其 matched_control n=25 margin +0.0517。

## 结论

- 正向：≥170° 翻转样本的镜像对特征相似度高于匹配对照、非翻转和合成样本。
- 这是子集机制证据，不是训练配方。
