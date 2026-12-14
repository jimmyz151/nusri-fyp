# SPNv3_baseline_v4.4_eps_261201

- 配置：`configs/SPNv3_baseline_v4.4_eps_261201.yaml`
- 日期：2026-12-01
- 权重：`checkpoints/SPNv3_baseline_v4.4_eps_261201/model_best.pth.tar`（目录不存在）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | missing | missing | missing | missing |
| sunlamp | missing | missing | missing | missing |
| synthetic | missing | missing | missing | missing |

## 结论

- 相对 v4 的唯一变量是 AdamW eps 1e-4 → 1e-8。`results/tables` 与 `logs` 没有三域测试文件。
- README 将其列为负结果并结项，未并入默认。相对当前发布 baseline 的三域差：missing。
