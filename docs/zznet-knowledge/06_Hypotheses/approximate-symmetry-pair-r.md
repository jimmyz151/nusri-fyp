---
id: KB-06-008
title: 近似对称关键点对 R：共享位置图与身份分配（`R_ENABLE`）
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-22
updated: 2026-12-22
audience: [human, agent]
tags: [stage4, pair-r, approximate-symmetry, heatmap-head, identity-assignment, D2-B, implementation]
sources:
  - configs/active/zznet-S-pair-r.yaml
  - src/nets/heads/vitpose_pair_r.py
  - src/config/default.py
  - src/nets/heads/__init__.py
  - src/nets/build.py
  - src/engine/inference.py
  - src/tools/diagnostics/verify_pair_r.py
  - src/tools/diagnostics/analyze_pair_r.py
  - results/diagnostics/pair_r_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/joint-q-failure-suppression.md
  - 06_Hypotheses/candidate-innovations.md
  - 04_Diagnostics/p8-p10-p12.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# 近似对称关键点对 R：共享位置图与身份分配

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**：配置、head、工厂/损失/日志接口、离线诊断与自检脚本已落地；**未启动训练、测试、真实数据 Probe、单 epoch 或子集试跑**，未写入任何训练/测试结果，未改 `README.md` 或 `current-state.md` 的比赛数字。
- 直接历史对照：`zznet-S_baseline_v1.9_d2b_261217_seed2025`（D2-B，seed 2025）。
- 拟用新 `EXP_NAME`：`zznet-S_baseline_v3_pair_r_261222_seed2025`；若执行日变化，按执行日替换 `YYMMDD` 并再次检查命名不冲突。当前 `checkpoints/`、`experiments/baseline_s/`、`logs/`、`results/tables/baseline_s/` 与 `results/tensorboard/baseline_s/` 均无同名目录。建议 GPU 1（单卡）。
- 工程自检：`src/tools/diagnostics/verify_pair_r.py` 在项目环境实际运行，结果 `results/diagnostics/pair_r_verify/summary.json`（28/28 通过，设备 `cuda:0`，含 CUDA BF16 autocast、全模型 B=1/B=2 训练/推理与权重保存重载；不使用 SPEED+ 原始数据）。
- 本方案只替换 D2-B 热图头的**输出表示及相应训练目标**，不声称真实域失败主要来自 180° 翻转，也不把近似对称的两种姿态当成等价正确解。

## 1. 研究假设（H1-pair-R）

> 四个近似对称的船体点对在图像中通常共享同一局部位置图，位置定位与“哪个身份属于哪一侧”的分配可由局部/全局特征与预测附件区域共同判定；显式分开共享位置回归 `S` 与身份分配 `P`，并在训练中分别监督位置与身份，可能减少跨域光照/外观变化下的单点和严重失效。

- **机制分解**
  - Setting / inference contract：Protocol A（GT RoI ×1.2、448×448 输入、11×112×112 热图、UDP σ=2、noflip、shift、D2-B 表面曝光 0.3、单模型单次前向、UDP/DARK、plain EPnP、无筛点/拒绝策略/RANSAC/重排/多候选/额外精修）。
  - Failure mode / measurable signature：Lightbox / Sunlamp `E_q*` 与 `fail30`（原始旋转误差严格 >30° 比例）偏高；同时检查位置恢复（`S` 与主体配对代价）和身份分配，而不是仅看端点编码误差。
  - Primitive：共享位置图 + 每对位置/像素的身份概率；身份 logits 由局部分支与全局/预测附件上下文共同调制。
  - Intervention：D2-B 热图头保留原两级反卷积、LayerNorm2d、GELU 与 1×1 Conv(128→11)，一次输出切为 `S[4]`、`D0[4]`、`A[3]`；新增上下文 MLP 与局部 1×1 投影，重建 11 张有序热图；训练损失 `L_main + 0.10·L_pair + 0.25·L_assign`。
  - Competing mechanisms：仅增加参数/容量、额外监督正则、附件池化/上下文分支本身、任务难度重加权；无消融时不能把总收益归因于“近似对称配对”或“附件消歧”。

## 2. 与历史负结果的区别

- **P8（身份错配 vs 定位）**：冻结 v1.1 在 clean 合成中身份错配很少（u10 81 点/0.061%），无约束重分配提升 <0.01 pp，GT 辅助重分配在压力集 fail30 0 救回；因此真实域失败不能被假定为身份混淆。本方案不是冻结特征上的“身份解耦后处理”，而是改变可训练热图头的输出表示与监督方式；首轮必须同时报告位置恢复、身份错配代理诊断与 `fail30`，若位置改善但身份误配或严重失败增多，应如实报告为负/混合结果。
- **P10/P12**：失败有强刚体结构且末段特征在光照压力下降，不能据此预言本头一定有效；它只是待检验的新归纳偏置。
- **与 Joint-Q（并行方案 Q）区别**：Joint-Q 只改训练损失 `mse_joint_q`、不改预测表示；pair-R 改共享位置/身份重建并新增损失。两者互斥：`R_ENABLE=True` 只允许 `HEATMAP_LOSS='mse'`，`mse_joint_q` 校验也拒绝 `R_ENABLE=True`；不得同时启用或叠加。
- **与历史负结果（N2/N3、K1、C1/C2、dense P、MiDGeom 各臂）**：不是同一机制；历史 negative/null 只作边界记录，不是永久否决。本方案仍是待训练验证的新设计，prior-art 状态为 `insufficient-search`，不写 novelty/first 或显著性声明。

## 3. 固定几何与通道

- 三维点：`src/utils/models/tangoPoints.mat` 的 `tango3Dpoints.T`，零基编号。
- 固定主体点对：`(0,2), (1,3), (4,6), (5,7)`，即 `I=[0,1,4,5]`、`J=[2,3,6,7]`；附件为 `8,9,10`；共 11 个互不重复编号，构造时校验。
- 几何自检：绕前 8 点质心的物体 Z 轴旋转 π，配对后每点三维残差约 `0.020 m`（实测 max 误差 `<1e-5 m`）。训练不读取新网格、可见性或对称标签。
- 输出通道语义（1×1 Conv 的一次输出切片）：`raw[:,0:4]=S`（配对共享位置回归，线性实值，GT `T=G_i+G_j` 峰值可达 2，不限幅到 1）、`raw[:,4:8]=D0`（局部分配 logits，线性实值）、`raw[:,8:11]=A`（三个附件原始热图，线性实值）。`S`、`A` 均无空间 softmax、非负截断或饱和激活。
- 重建：`P=sigmoid(D)`，`H_I=S·P`，`H_J=S·(1−P)`，`H_8:11=A`；先 `cat([H_I,H_J,A], dim=1)` 得到分组顺序 `[0,1,4,5,2,3,6,7,8,9,10]`，再按同一索引列表取回原通道顺序 `[0,1,2,3,4,5,6,7,8,9,10]`。PnP 始终收到原索引顺序的 11 张热图。

## 4. 网络与初始化

- 沿用 `ViTPoseHead` 的两级反卷积（k=4, stride=2, padding=1, bias=False）、`LayerNorm2d`、GELU 与 ViTPose 初始化（normal std=0.001、零偏置）；`V=features[0]` 为 `[B,384,28,28]`，第二次激活后 `F` 为 `[B,128,112,112]`，原 `1×1 Conv(128→11,bias=True)` 单次输出后切片。
- 附件上下文只用**预测** `A`：每个附件 `w=relu(A.detach())²`，`w=w/max(sum_xy(w),1e−6)`；全非正时权重为零、池化向量为零；`F` 加权求和得到 `[B,3,128]`，保持附件顺序 `8,9,10`。仅池化权重对 `A` 切断反传，`F` 仍有梯度；`A` 继续经主 MSE 训练。无 GT 池化、无 teacher forcing、无训练/推理切换。
- 全局拼接：`mean_xy(V)`（384 维）与按 `8,9,10` 展平的附件池化特征（384 维）得到 768 维；`LayerNorm(768, affine=True) → Linear(768,128) → GELU → Linear(128,128)`，reshape 为 `U[B,4,32]`（两 Linear 均带偏置）。局部分支 `Z=Conv1×1(128→32,bias=False)(F)`。
- 动态分配：`D = D0 + einsum('bkc,bchw->bkhw', U, Z)/sqrt(32)`。所有重建仅从特征计算一次；`decode(features)` 返回 `H`，训练与推理共用同一内部函数。
- 初始化顺序：先完成原 `ViTPoseHead` 模块与 ViTPose 初始化，再构造新层（LayerNorm 增益 1/偏置 0；两个 Linear 与局部 Conv Xavier uniform、偏置全零），并保存/恢复 CPU RNG，避免改变公共模块/数据随机流。
- 参数核对：新增 `1,536 + 98,432 + 16,512 + 4,096 = 120,576`；总参数 `22,725,003 → 22,845,579`（构建实测一致）。推理/部署保留分配分支；`strip_training_only_heads` 不删除任何部分。
- 精度：普通卷积（反卷积、1×1 预测、局部投影）可在 BF16 autocast 下运行；池化、上下文 MLP、动态 einsum/矩阵乘、`D/P/sigmoid`、重建与新增损失显式置于禁用 autocast 的 FP32 路径（训练损失也在自己的禁用 autocast 上下文中计算）。
- 兼容性：`R_ENABLE=False` 时 `make_heatmap_head` 仍返回原 `ViTPoseHead`，D2-B 路径与旧权重严格加载兼容。原 11 通道输出卷积与 R 头同形状 (11,128,1,1) 但语义不同，**不得**把训练好的 D2-B `model_final` 最末层当作 R 初始化/断点；R 配置校验拒绝 `MODEL.PRETRAIN_FILE`，只从原始 DeiT III 预训练主干训练。已检查 `decode(features)` 调用方（工具/诊断）与 `tb_figures`/`cost.py`：均通过 head 契约或模型前向读取 11 热图，不依赖额外预测头。

## 5. 损失与记录标量

- 主损失始终复用原 `LossHeatmapMSE`：`L_main = mean_batch mean_11 sum_xy (H−G)²`，附件权重 1.0，不被有效性 `v` 改写，不改变裁剪尾部处理。
- 中心有效性 `v`（只用于身份分配纳入）：`p` 为 `targets['keypoints']` `[B,11,2]`（顺序 x,y，裁剪后归一化），
  `v_i = 1[0≤p_x≤1 且 0≤p_y≤1] · 1[sum_xy(G_i)>0]`。
  坐标与 `G` 必须有限；非有限、错误形状/通道/点数显式 `ValueError`。框外点可保留非零高斯尾部，故不能只用 `G.sum()>0` 判断。
- 共享位置损失（保留一端/两端出框尾部的空间监督，不把 sum 改 max）：
  \[
  T=G_I+G_J,\qquad L_{pair}=\operatorname{mean}_{b,k}\sum_{x,y}(S_{b,k}-T_{b,k})^2.
  \]
- 身份分配软标签（`T` 加权 soft-label BCEWithLogits，稳定形式避免逐像素除以微小 `T`）：
  \[
  \ell_{b,k}=\frac{\sum_{xy}[G_i\,\mathrm{softplus}(-D)+G_j\,\mathrm{softplus}(D)]}{\max(\sum_{xy}T,10^{-6})},
  \]
  仅当 `v_i` 与 `v_j` 同时为真时纳入；每图按有效对数平均（分母至少 1，空图为可微零），再对 batch 平均得 `L_assign`。无效点的高斯尾部不作身份标签。完全重叠时最优 `P=0.5`，交叉熵为 `ln 2`（不要求为零）。
- 总损失：`L = L_main + 0.10·L_pair + 0.25·L_assign`；权重从 `R_PAIR_WEIGHT`/`R_ASSIGN_WEIGHT` 读取，外层 `LOSS_FACTORS=[1.0]` 不重复加权。
- `loss_items`（全部 detached 标量，仅走现有 trainer 平均/epoch stats，无额外 backward、无跨 batch 图缓存、无整批热图缓存）：`hmap` 为该头总损失，另记录 `r_main`、`r_pair`、`r_assign`、`r_pair_weighted`、`r_assign_weighted`、`r_valid_pairs`（每图有效对数均值）、`r_empty_pool_ratio`（`(B,3)` 附件中池化为空的占比）、`r_assign_entropy`（GT 支持区域的预测分配二值熵：`sum_xy T·H(P)/max(sum_xy T,1e−6)`，仅在有效对上按图平均，空为 0）。以上均已加入 `src/train.py:TB_KEY_TAGS` 与 `src/tools/export_tensorboard.py:KEY_TAGS`/日志解析。`P` 不是校准后的姿态置信度，仅作分配内部量。

## 6. 工程自检与算子统计（实际运行，无数据）

脚本：`src/tools/diagnostics/verify_pair_r.py --json results/diagnostics/pair_r_verify/summary.json`（项目中实际运行，28/28 通过；`cuda:0` BF16 覆盖）。主要项：

- 配置解析/互斥：R 相对 D2-B 生效差异仅声明字段；拒绝 baseline/dense、负/非有限权重、dim≠32、非法融合/neck、非 mse（含 `mse_joint_q` 叠加 Q）、开启 middle/consistency/distill/ODR/ensemble、修改 ROI/协议、PRETRAIN_FILE、冻结主干等；baseline/D2-B/MidGeom 历史配置仍通过。
- 几何与理想重建：四对 Z 轴 π 残差 `0.020 m`；使用坐标不同、近重叠与完全重叠的人工高斯，直接 `S=T` 与 `P=G_i/T`（`T=0` 处 `P=0.5`）重建全部 11 通道误差 `<1e−6`、附件不变、`H_i+H_j=S`、峰值 `T_max>1.5` 未限幅；交换一对标签且 `D` 取负只交换该对输出且分配损失不变；完全重叠 `D=0` 时分配损失 `ln 2` 且 `D` 处最小。
- 头级/全模型：工厂只保留唯一 `heatmap` 注册名；参数 22,845,579、新增 120,576；公共模块初始化与 RNG 保持；B=1/B=2 训练/推理 shape 与公式对齐；单次反卷积/共享解码；同输入同权重替换 GT 不改变 `H`；训练/推理 `H` 逐位一致；非退化梯度覆盖 `V/F/S/D0/A`、上下文 MLP 与局部投影；池化权重对 `A` 梯度切断而异分支 `F`/主 MSE 到 `A` 仍非零；空有效对为可微零、不要求身份梯度；一端出框尾部/两端出框空尾部/整图无效对/全负附件/极端 logits `±100` 前反向有限；非有限/坏 shape 显式报错。
- BF16：CUDA autocast 下 `H`/上下文输出与新增损失为 FP32，梯度有限；权重保存再加载推理一致；R-off D2-B 旧 `model_final` 严格加载通过，R 模型严格加载 D2-B 权重失败（缺新参数）。
- 浮点/部署：基线 FLOPs `48,070,150,144`；R `48,185,985,024`，差值 `115,834,880` 恰为新增上下文 Linear、局部 1×1 Conv、动态 einsum 与池化 bmm 的 2×MAC；`FlopCounterMode` 会计入动态 einsum（3,211,264）与池化 bmm（9,633,792），但不计 elementwise 池化/归一化/均值等算术；这些分支在模型前向与推理时延中仍会实际执行，复杂度说明不把它们漏报为零成本。
- 诊断与导出：`_pose_diagnostics` 的 pair 字段仅在 `R_ENABLE` 或 `TEST.PAIR_DIAGNOSTIC=True` 时增加，既有字段/预测/解算不变；离线 `analyze_pair_r.py` 用合成 `.mat` 验证固定/最小主体 RMSE、交换对数、每帧多对频率、GT 间距分层、配对救回/新增/持续失败与 `dark_error_px>10 px` 的 fail30 分层，缺字段写 `missing`；TensorBoard tags 两处相等且导出解析包含 `r_*`。
- 未验证/未执行项：未做真实数据训练/测试/Probe/单 epoch；未做真实域或验证域精度/时延/训练成本测量（`missing`）；未跑真实 dataloader/增强流水线；未实现/运行消融臂；未测同机训练峰值显存与耗時；不伪造任何数值。

## 7. 机制诊断与证伪条件

- **离线机制诊断**：后续授权评测在 `_pose_diagnostics` 内使用已有 crop 像素 `refined` 和 `gt`（仅 R 或显式 `TEST.PAIR_DIAGNOSTIC=True` 启用），每对固定编号代价 `C_id=||u_i−g_i||²+||u_j−g_j||²`、交换代价 `C_swap=||u_i−g_j||²+||u_j−g_i||²`；保存每对代价与 GT 间距、每帧固定/最小主体 RMSE、`C_swap<C_id` 数与多对同时更优标记。离线脚本 `analyze_pair_r.py` 汇总固定编号与取较小值后的主体 RMSE、`C_swap<C_id` 对数和每帧多对同时更优频率，按 GT 两点间距分层（小间距即投影重叠，解释需谨慎）。仅事后诊断，不进行 GT 纠错或推理换点。
- 既有产物若只有 `dark_error_px` 而无 GT 坐标或配对字段，不能反推交叉距离，也不从 `dark_error_px` 距离重算；分析器返回 `missing`，不擅自重跑。`_pose_diagnostics` 新保存的字段只用于离线分析，不改变求解。
- **证伪/判读条件**：首轮只比较完整 R 与同 seed D2-B。若位置图指标改善但 `C_swap<C_id`/身份误配指标或 `fail30`/严重失败增加，必须如实报告为混合或负结果；若两真实域 `E_q*`、`E_pose*`、`fail30` 无共同改善，不宣称跨域收益。即使总指标改善，**无消融也不能把收益归因于近似对称配对或附件消歧**；`P` 也不被解释为校准姿态置信度。
- **待做消融（后续独立授权后再跑，首轮不自动启动）**：① 静态分配 `D=D0`（去掉动态点积分支）；② 去掉附件上下文而保留全局特征（仅 `mean_xy(V)` 调制）；③ 相同容量非几何配对（打乱/非对称点对对照）。另需单变量或等价对照判别额外容量与附件池化本身的影响。

## 8. 独立授权后的报告约定

- 第 30 轮 `model_final`；Lightbox 6740、Sunlamp 2791、Synthetic validation 11994。真实域分别报 `E_q*` [deg]、`E_t*`、`E_pose*`；Synthetic 报 raw；三域均报原始旋转误差严格 `>30°` 的 `fail30` 数量与比例、`>90°`、`>150°`、P95/P99、最差 `ceil(5%·n_valid)` 均值；另列 reject、无效解、覆盖率与总失败率，无效样本不从总分母删除。
- 报告推理参数、FLOPs、同机时延中位数/P95 及训练成本，未测写 `missing`（成本算子说明见 §6）。
- 从逐帧结果按域和唯一 `filename` 配对 D2-B 同 seed，检查缺失与重复；使用 `heat_eR` 的度数，避免对 raw 重复转弧度；分别列出救回、新增和持续失败。用 `dark_error_px` 统计每帧超过 10 个输入 crop 像素的点数 0–11，按 `fail30` 分层。B、H 同 seed 仅作横向参考。
- 真实域已接触，不能用来调权重、阈值或选 checkpoint。单 seed 只作探索，不宣称显著或首创；SHIRT 保持封存；HIL 为开发域，不写盲测。

## 9. 2026-12-24 Pair-Direction（仅实现）

> 直接对照 Pair-R。保持原始 Pair-R 表示与损失，只监督动态身份向量 `U` 的相机系点对方向。详见 [pair-direction.md](pair-direction.md)。未启动训练或测试。

## 10. 拟执行命令（未执行）

建议 GPU 1；以下命令均**未执行**。实际启动前必须按安全不变量获得用户确认并核对 `EXP_NAME`、配置、GPU 与命令。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-pair-r.yaml
export EXP=zznet-S_baseline_v3_pair_r_261222_seed2025

# 训练（30 epochs，单卡 GPU 1；执行日若不同请替换 EXP 中 YYMMDD 并确认无冲突）
"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True

# 三域全量评测（model_final；TEST.REPORT_COST True 另测同机时延，可按授权范围取舍）
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv

# 授权评测完成后离线分析（示例；reference 为同 seed D2-B）
"$PY" src/tools/diagnostics/analyze_pair_r.py \
  --run "$EXP" \
  --reference zznet-S_baseline_v1.9_d2b_261217_seed2025 \
  --domains lightbox sunlamp synthetic \
  --json "results/diagnostics/pair_r_${EXP}.json"
```
