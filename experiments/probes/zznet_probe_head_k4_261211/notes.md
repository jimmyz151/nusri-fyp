# zznet_probe_head_k4_261211

- 日期：2026-12-11
- 对象：`ViTPoseHead` 反卷积，无归一化，权重置 1。输入 1×8×28×28 单 token 脉冲。不训练。

## 指标

- kernel 4：两层均为 kernel 4、stride 2、padding 1。输出 112×112。非零行 37–46。
- kernel 2：padding 0。输出同样 112×112。非零行 40–43，不越过该 4×4 块。

## 结论

- kernel 4 会混入相邻 token。kernel 2 在 token 边界上不混合。正向。yacs 默认仍是 2。
