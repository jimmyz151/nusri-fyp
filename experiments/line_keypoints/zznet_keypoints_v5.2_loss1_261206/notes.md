# zznet_keypoints_v5.2_loss1_261206

- 配置：`configs/zznet_keypoints_v5.2_loss1_261206.yaml`
- 日期：2026-12-06
- 权重：`checkpoints/zznet_keypoints_v5.2_loss1_261206/model_best.pth.tar`（epoch 30）

## 指标（synthetic：全量 11,994；strict spnv3，reject 0）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.75434 | 0.08800 | 0.06282 | 0 |
| sunlamp | 3.88794 | 0.11728 | 0.08729 | 0 |
| synthetic | 0.40894 | 0.01567 | 0.01002 | 0 |

## 结论

- 相对当前发布 v4.5：lightbox +2.3%，sunlamp +6.1%，synthetic −5.6%。
- 相对 v5.1（唯一变量：分割损失 0.1→1.0）：lightbox +0.5%，sunlamp +6.5%，synthetic −1.8%。
- 负结果。系数 1.0 不采用，该方向结项。
