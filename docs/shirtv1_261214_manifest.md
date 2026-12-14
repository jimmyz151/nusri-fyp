# SHIRT v1 数据清单（2026-12-14）

外部轨迹验证数据，**封存至方法冻结**后才能用固定权重逐帧评测。本清单只记录数据、标签与几何核对结果，不含任何推理或分数。评测口径见 [instruction.md](../instruction.md) §3–§5，适配代码见 `configs/active/zznet-S-shirt-eval.yaml` 与 `src/tools/shirt_eval.py`。

## 来源与目录

| 项 | 值 |
| --- | --- |
| 压缩包 | `/opt/data/private/SHIRT/shirtv1.zip`，3,008,447,727 B，sha256 `7c019d93a0bfd23cddde6dd70cb6aa623acb4c148c39be8e0a0d97624344b8df` |
| 解压目录 | `/opt/data/private/SHIRT/shirtv1/`，3.0 GB |
| 许可 | CC BY-NC-SA 4.0（见解压目录 `LICENSE.md`） |

| 轨迹 | 姿态 JSON | 帧数 | `lightbox/images` | `synthetic/images` |
| --- | --- | ---: | ---: | ---: |
| roe1 | `roe1/roe1.json` | 2,371 | 2,371 | 2,371 |
| roe2 | `roe2/roe2.json` | 2,371 | 2,371 | 2,371 |

- 图像 1920×1200 单通道灰度 JPEG；`metadata.json` 记 `cam_step` 5 s、`sim_duration` 11,854 s、`num_images` 2,371。
- 每条轨迹的 JSON 同时服务 `lightbox/` 与 `synthetic/`；两目录文件名集合与 JSON 完全一致，但像素不同。`lightbox` 为硬件在环，`synthetic` 为同轨迹渲染，**分开报告**，后者只作诊断。
- 姿态字段沿用 SPEED+ 约定：`q_vbs2tango_true` 为 scalar-first 四元数 `[qw,qx,qy,qz]`，`r_Vo2To_vbs_true` 为相机到目标原点的位置，单位 m；三维点为 `src/utils/models/tangoPoints.mat` 的 11 点。相机为 `camera.json`（K = 3020.006, 960/600；畸变 `[k1,k2,p1,p2,k3]`）。

## 生成标签

```bash
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
$PY src/tools/shirt_eval.py prepare --execute
$PY src/tools/shirt_eval.py check --domains lightbox synthetic
```

每条轨迹的两个子域各写 `<traj>/<domain>/labels/<domain>.csv`，36 列，与 SPEED+ 相同；框为 11 点投影最小/最大框。

| CSV | 行数 | sha256 | 投影最大残差 |
| --- | ---: | --- | ---: |
| `roe1/lightbox/labels/lightbox.csv` | 2,371 | `5a9eb4d09233076d5667562caf3057413e2aee63ace29721494d27be41f8b595` | 1.02e-4 px |
| `roe1/synthetic/labels/synthetic.csv` | 2,371 | `5a9eb4d09233076d5667562caf3057413e2aee63ace29721494d27be41f8b595` | 1.02e-4 px |
| `roe2/lightbox/labels/lightbox.csv` | 2,371 | `a4383d93454e0036de62134d31b287cbe9b42ece5b93141a668845897a9e0803` | 2.53e-4 px |
| `roe2/synthetic/labels/synthetic.csv` | 2,371 | `a4383d93454e0036de62134d31b287cbe9b42ece5b93141a668845897a9e0803` | 2.53e-4 px |

## 几何核对

1. 姿态与 CSV：四元数单位化误差 ≤ 2.2e-16，`t_z > 0`，CSV 与 JSON 按文件名一一对应。
2. 投影往返：CSV 中的 11 点与 `cv2.projectPoints` 最大残差 < 3e-4 px（含畸变）。
3. 图像对齐（每域固定种子抽 16 帧）：投影点到图像强边缘的平均距离应显著小于背景随机点。

| 轨迹/子域 | 关键点—边缘 [px] | 背景—边缘 [px] | 比值 |
| --- | ---: | ---: | ---: |
| roe1/lightbox | 4.75 | 6.72 | 0.71 |
| roe1/synthetic | 2.75 | 13.03 | 0.21 |
| roe2/lightbox | 8.90 | 27.40 | 0.32 |
| roe2/synthetic | 5.54 | 190.43 | 0.03 |

结论：相机、坐标、点序与畸变约定一致，标签可直接用于固定权重的逐帧评测。

## 评测限制

- SHIRT 与 SPEED+ 同属硬件在环，只能支持同目标轨迹迁移；不能据此写跨目标或在轨泛化。
- 不套 SPEED+ 星号阈值，报原始 `E_q`、`E_t`、`E_pose`；ROE1/ROE2 分开，按真实帧序与连续时间块统计。
- 不微调、不滤波、不按 SHIRT 结果选权重、种子或阈值。方法冻结前不跑推理。
- 当前快照没有 SHIRT 评测分数，任何表格中记为 `missing`。
