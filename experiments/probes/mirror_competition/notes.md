# mirror_competition

- 日期：目录名未带日期。
- 对象：风格 alpha 下的特征 margin 与热图 own−mirror margin。union n=21，v3 n=5，synthetic n=40。

## 证据

- union clean：eR 均值 99.992°，≥170 为 1，特征 margin +0.4079，热图 margin +0.0454。
- union style_a1.00：eR 125.186°，≥170 为 5，特征 margin +0.3209，热图 margin −0.0855。a0.25/0.50/0.75 的热图 margin 为 −0.0400/−0.0489/−0.0220。
- v3 clean：eR 162.054°，≥170 为 4/5，热图 margin −0.0621。加风格后热图 margin 为 −0.0804 至 −0.1037。
- synthetic clean：eR 0.404°，热图 margin +0.9572；a1.00 时 eR 0.521°，热图 margin +0.9498。

## 结论

- 正向：已知翻转样本的热图余量接近 0 或为负；合成样本约 +0.95。风格把 union 热图余量推到负值。
- 这是子集机制，不是修复方案。
