---
id: KB-06-025
title: MiDGeom-CADPartial：CADFeedback 的 L_read 直接梯度部分回传（λ=0.50）
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-29
updated: 2026-12-29
audience: [human, agent]
tags: [stage4, midgeom, cad-feedback, cad-partial, readout, gradient, implementation, evidence-boundary]
sources:
  - configs/active/zznet-S-midgeom-cad-feedback.yaml
  - configs/active/zznet-S-midgeom-cad-partial.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/config/default.py
  - src/nets/layers/cad_feedback.py
  - src/nets/backbones/vitpose.py
  - src/nets/build.py
  - src/nets/loss/cad_feedback_loss.py
  - src/tools/diagnostics/verify_midgeom_cad_partial.py
  - results/diagnostics/midgeom_cad_partial_verify/summary.json
related:
  - 06_Hypotheses/midgeom-cad-feedback.md
  - 06_Hypotheses/midgeom-cad-decoupled.md
  - 06_Hypotheses/midgeom-cad-voting.md
  - 06_Hypotheses/midgeom-cad-readout.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-CADPartial：CADFeedback 的 L_read 直接梯度部分回传（λ=0.50）

## 0. 状态与结论先行

- **仅实现及无数据自检**。未启动训练、正式测试、子集评估、单 epoch 试跑、真实数据 Probe 或后台排队；未改 `README.md`、历史配置或已完成记录；未预填实验结果，未进入 Stage 5，未锁定方法，未正式关闭方向。
- 直接 parent：原版 **MiDGeom-CADFeedback**（`configs/active/zznet-S-midgeom-cad-feedback.yaml`，`zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025`）。新配置 `configs/active/zznet-S-midgeom-cad-partial.yaml` 经同一版默认值合并后仅 `EXP_NAME` 与 `CAD_FEEDBACK.READOUT_GRAD_SCALE` 不同。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025`；建议物理 GPU 1；seed 2025；30 epochs（继承父配置）；已核对 `experiments/`、`checkpoints/`、`logs/`、`results/tables/`、`results/tensorboard/` 无同名项。
- 唯一算法改动：只把 `0.1 × L_read` 直接回到注入前第 8 Block 特征 `F8` 的梯度乘以固定 `λ=0.50`；读出头参数梯度、CAD 反馈到后续 Block 的路径、主任务与 H 辅助监督均不变。不增加参数/buffer/随机初始化/另一套读出权重。
- 工程自检：`src/tools/diagnostics/verify_midgeom_cad_partial.py` **16/16 通过**（`results/diagnostics/midgeom_cad_partial_verify/summary.json`，`cuda:0`，外层 BF16/内层 FP32；旧 CADFeedback 22/22、CADDecoupled 13/13、CADVoting 18/18 自检仍通过，旧报告未覆盖）。
- 推理路径与 CADFeedback 完全一致：推理读出 1 次；训练期 λ=1 读出 1 次，λ<1 读出 2 次。Params/FLOPs 与 CADFeedback 持平，相对 H 增量相同（见 §5）。
- 本臂只检验部分回传是否比 λ=1（CADFeedback）或 λ=0（CADDecoupled）更合适；即使优于某个 CAD 端点，也须独立说明相对 MiDGeom-H 的差距。单 seed 只判方向；HIL 为开发域。

## 1. 选择理由与反证

已有两个端点（均为 seed 2025，原记录见 `experiments/baseline_s/`）：

| 直接梯度 | Lightbox E_q* / fail30 | Sunlamp E_q* / fail30 | LB / SL E_t* |
| --- | ---: | ---: | ---: |
| CADFeedback，λ=1 | 2.900746° / 61 | 3.113557° / 19 | 0.01792 / 0.01881 |
| CADDecoupled，λ=0 | 2.761537° / 49 | 3.383277° / 25 | 0.01766 / 0.01852 |
| H（直接主比较，同 seed） | 2.739549° / 50 | 3.261023° / 19 | 0.01530 / 0.01791 |

- λ=1 对照 `zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025`；λ=0 对照 `zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025`。
- 切断读出监督到主干的直接梯度后，Lightbox 改善、Sunlamp 退化。两端 Lightbox 角误差和两域平移误差均高于 H。固定中点 0.50 只验证部分回传是否更合适，不做网格搜索或调度。
- 反证：错误整体姿态同样可能满足 CAD 几何关系，本实验无法保证识别几何自洽的翻转；训练随机性与优化轨迹也能解释端点差异。

## 2. 实现与梯度语义

现有 FP32 几何块内，`F8_f` 是注入前原始特征，`R` 是同一组可训练读出参数：

```python
q, g = CadGeometryReadout.forward(self, F8_f)  # 始终保持原始反馈图
q_geo, s = perspective_cad_feedback(q, g, self.W, self.Xn)
discrepancy = cad_discrepancy_maps(q, q_geo)
injection = self.inject(discrepancy)
F8_new = F8_f + injection

q_loss = g_loss = None
if self.training and self.use_separate_readout_loss:
    base = F8_f.detach()
    lam = self.effective_scale
    F_loss = base if lam == 0.0 else base + lam * (F8_f - base)
    q_loss, g_loss = CadGeometryReadout.forward(self, F_loss)
```

- `F_loss` 的数值等于 `F8_f`，只有对 `F8_f` 的偏导数乘以 `lam`；因此前向输出、损失值与 `q_loss/g_loss` 数值与 λ=1 相同，直接项 `∂(0.1 L_read)/∂F8 = lam · 参照值`；读出层卷积/FC 参数梯度与反馈路径不变。
- 保持第 8 Block 输出后、第 9 之前的现有插入点；H 的第 8 层特征仍在注入前捕获；保留 CLS 旁路、FP32 且关闭 autocast 的几何计算、固定 `W`/`Xn`、透视修正、Gaussian 差值与零初始化注入。
- 有效 λ 在构造函数解析一次：`effective_scale = 0.0 if decouple_readout else readout_grad_scale`；统一属性 `use_separate_readout_loss = (effective_scale < 1.0)` 供模块与 `src/nets/build.py` 共用。旧 `DECOUPLE_READOUT=True` 且新项保持默认时有效 λ=0.0，继续走原 detach 路径；旧 voting 保持原行为。
- `src/config/default.py` 默认 `CAD_FEEDBACK.READOUT_GRAD_SCALE=1.0`，拒绝布尔、非有限与 `[0,1]` 越界值；非默认值仅允许在 `ENABLE=True`、`READOUT='fc'`、`DECOUPLE_READOUT=False` 下使用，与 voting 或 `DECOUPLE_READOUT=True` 同用报错。
- `src/nets/build.py` 在 `is_train=True` 且需要独立监督时取 `cad_aux['q_loss']`、`cad_aux['g_loss']`；缺键或 CAD 模块处于 eval 状态明确报错，不回退到 `q/g`。其他情况沿用原逻辑。
- 未改 `src/nets/loss/cad_feedback_loss.py` 的 target、坐标约定与归约；总损失仍为 `L_main + 0.1 L_geo + 0.1 L_read`，`L_read = SmoothL1(q,q_gt) + SmoothL1(14g,14g_gt)`，两项 `beta=1`、分别取 mean；未改成 `0.05 L_read`，未挂全局缩放 hook，未 detach 反馈路径或缩放读出头参数梯度。

## 3. 文献核对与证据边界（截至 2026-12-29）

- [Qiao 等，DeFRCN，ICCV 2021，式 3–4](https://openaccess.thecvf.com/content/ICCV2021/papers/Qiao_DeFRCN_Decoupled_Faster_R-CNN_for_Few-Shot_Object_Detection_ICCV_2021_paper.pdf)：以系数控制分支向上游传播的梯度，并包含可学习仿射层；本臂仅借用反向缩放思想，不增加仿射层。
- [Han 等，CVPR 2022，第 8 页](https://openaccess.thecvf.com/content/CVPR2022/papers/Han_Few-Shot_Object_Detection_With_Fully_Cross-Transformer_CVPR_2022_paper.pdf)：讨论 DeFRCN 对照；其检测表现不能外推到 SPEED+。
- [Ganin 等，JMLR 2016，梯度反转层](https://jmlr.org/papers/volume17/15-239/15-239.pdf)：前向恒等配合自定义反传；本臂使用正系数，不做梯度反转或目标域适配。
- [Castro 等，CRT-6D，WACV 2023，图 2](https://openaccess.thecvf.com/content/WACV2023/papers/Castro_CRT-6D_Fast_6D_Object_Pose_Estimation_With_Cascaded_Refinement_Transformers_WACV_2023_paper.pdf)：投影关键点与注意力进行位姿细化；本臂只保留仓库原有的单次 CAD 反馈。
- 分类：`same-mechanism-elsewhere`（分支反向缩放已有先例）；SPEED+ 上的效果、最佳 λ 与组合创新性均未确认；引文链尚未穷尽。
- 可比性参照 [Park 与 D’Amico，SPNv3，摘要](https://arxiv.org/abs/2409.11661) 的合成训练与硬件在环评测设定；外部论文结果不作为组内对照，所有数字以本仓库相同解码/评测路径为准。

## 4. 固定配方与判读规则

- 从原 DeiT III ViT-S/16 预训练权重起训，Synthetic-only，448×448，seed 2025，单卡 batch 32，30 epochs，AdamW，LR 0.001，cosine，warmup 1 epoch，BF16，`AUTO_RESUME=False`。沿用 D2-B、noflip + shift、H 的 12 层独立投影拼接、44 通道几何辅助头、camera 方向和 gaussian_target；其余增强/训练参数由父 YAML 决定。禁止加载 H 或其他实验的训练权重。
- Protocol A，GT RoI ×1.2，`model_final.pth.tar`，单模型单次前向，11×112×112 热图，UDP/DARK，plain EPnP，无 TTA/RANSAC/筛图/拒绝；失败解、非有限值和拒绝样本留在分母。禁止用 HIL 调参、选 checkpoint、拟合统计或训练；公开 HIL 历史结果参与本轮设计，须披露为目标域开发。本轮不跑 SHIRT。
- 主比较锁定 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`。在两真实域分别比较 `E_q*` 和 `fail30`（原始角误差严格大于 30° 比例），按新臂减 H 报差值；只有四个差值都小于零才能写“双域主指标共同改善”；持平、单域收益或准确率与尾部冲突逐项写清，披露 `E_t*`/`E_pose*` 代价。单 seed 只判方向。
- 若以后获准跑完并具备逐帧结果，按 filename 配对汇报修复/新增/共同失败数，独立帧二元失败事件按协议做 exact McNemar，连续指标按固定种子做 10,000 次配对 bootstrap 和 95% 区间；逐域报告样本数、四项指标、fail30 计数和比例、reject、训练/推理参数、推理 FLOPs、batch 1 前向延迟中位数/P95、训练耗时和峰值显存，磁盘没有的数写 `missing`。

## 5. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_cad_partial.py`；结果 **16/16 通过**（`results/diagnostics/midgeom_cad_partial_verify/summary.json`，`cuda:0`；只用随机张量、随机合法姿态和 `src/utils/models/tangoPoints.mat`；无训练数据/预训练权重/优化器更新）。

| 项 | 结果 |
| --- | --- |
| 0 配置与校验 | 新/父配置仅 `EXP_NAME`、`READOUT_GRAD_SCALE` 不同；`ENABLE True`/`fc`/`DECOUPLE False` 保留；布尔、NaN/Inf、越界、孤立 scale、voting/decouple 冲突均拒绝；旧 decoupled/voting/H 接受 |
| 1 构造 | state_dict schema/初值与 CADFeedback 逐位一致；构造 RNG 一致；参数 55,737 无新增；零初始化注入；FP64 buffer；`effective_scale/use_separate_readout_loss` 正确 |
| 2 同权复制 | 636/636 key 逐位复制（含共享 R 与 inject） |
| 3 前向/损失 | eval 热图与训练总损失/日志项 max abs diff 全为 `0.0`（λ=1/0.5/0、旧 Decoupled） |
| 4 读出次数 | train λ=1: 1、λ<1: 2（0.5 第二路 requires_grad=True；0 与旧 decoupled 为 False）、voting: 1、H: 0；eval 全为 1；`q_loss/g_loss` 与 `q/g` 数值 diff `0.0` |
| 5 直接梯度 | 对原始注入前 F8 求 `0.1 L_read` 梯度：λ=1 非零（max 4.91e-5）；λ=0.5 逐元素 `0.5×` max abs err `0.0`；λ=0 为 None；读出层 conv/FC/bias 参数直接梯度逐元素 err `0.0`；`L_read` 数值 diff `0.0` |
| 6 非零注入反馈梯度 | 零注入下游标量到读出头梯度为 0；统一固定非零注入后下游标量经反馈到读出层梯度非零且 λ=1/0.5/0（及 decoupled）逐元素 max abs err `0.0` |
| 7 build.py 真实总损失入口 | 返回的可微总损失（非 detached `cad_read_weighted`）对注入前 F8 求导：`G_total(0.5)=G_other+0.5*G_direct(1)`（`G_other=G_total(0)`），max abs err `1.55e-8`（容差 `2e-4`）；读出参数总梯度 max err `8.70e-7`（容差 `1e-5`）；未要求总梯度减半 |
| 8 显式报错 | 去掉 `q_loss/g_loss` 或缺键时明确 RuntimeError；CAD 模块 eval 明确 RuntimeError；无 q/g 回退 |
| 9 外层 BF16 / 内层 FP32 | 各臂辅助张量 FP32；`perspective_cad_feedback` 运行于 autocast 关闭且输入 FP32；BF16 B=1/B=2 前向反向有限、读出头梯度非零；BF16 外层总损失关系 max abs err `1.37e-8`（容差 `5e-2`） |
| 10 推理/重载 | 推理单读出路径；strict 重载 err `0.0`；schema 相同、FP64 buffer；strip 后推理参数 22,780,740、training-only 0 |
| 11 成本/计时 | 训练 **23,983,728** / 推理 **22,780,740** / 训练专用 1,202,988 / CAD 55,737；推理 FLOPs **48,096,119,910**，与 CADFeedback 相同；相对 H 增量 +55,737（训练/推理参数）与 +25,969,766 FLOPs；训练期第二次读出（B=32，`CadGeometryReadout.forward`）median 0.317 ms / P95 0.399 ms（30 次，`cuda:0`） |
| 12 旧自检兼容 | CADFeedback 22/22、CADDecoupled 13/13、CADVoting 18/18 在临时 JSON 路径下仍通过；旧 `summary.json` 哈希未变 |

推理 latency、训练耗时与训练峰值显存：`missing`（待正式运行/测试记录；本次仅无数据自检）。

## 6. 待确认命令（本轮不启动）

环境按 `08_Protocol/server-and-tensorboard.md` §1；物理 GPU 1；完整 `EXP_NAME` 已核对无同名目录。日志按服务器文档 §7：训练 `logs/<EXP_NAME>.console.log`（Rank-0 `logs/<EXP_NAME>/train_*/`），三域测试 `logs/<EXP_NAME>.test_{lightbox,sunlamp,synthetic}.console.log`。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-cad-partial.yaml
export EXP=zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

```bash
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" TEST.REPORT_COST True \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" TEST.REPORT_COST True \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" TEST.REPORT_COST True \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

只有用户后续明确确认的作业才可执行；以后每个获准作业完成后，在当轮根据落盘结果更新 `experiments/baseline_s/<EXP_NAME>/notes.md` 与 `metrics.csv`、`docs/zznet-knowledge/00_Index/current-state.md` 及相应证据/决策文档；不得自动补 seed、切换阶段、关闭方向或锁定方法。
