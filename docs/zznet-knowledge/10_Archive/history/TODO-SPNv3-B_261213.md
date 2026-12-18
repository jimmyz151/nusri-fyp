---
id: KB-10-HIST-TODO-SPNv3-B-261213
title: "SPNv3-B 服务器复现实验"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-SPNv3-B_261213.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

> 归档：2026-12-13。这是 SPNv3-B 线的服务器计划存档，只作经验参考，不再执行。现行计划是 [TODO.md](../../TODO.md)，B 代码审查是 [review-SPNv3-B.md](review-SPNv3-B.md)。

# SPNv3-B 服务器复现实验

本页保留 B 版历史计划，审查依据见 [review-SPNv3-B.md](review-SPNv3-B.md)。当前 S 版实验按 [TODO.md](../../TODO.md) 执行。先锁定配置和评价指标，训练只用 synthetic。命令从 zznet 根目录执行，单 GPU 串行。计划脚本默认只打印命令，加 `--execute` 才执行。不要把旧 weights 与当前 UDP 混用。

## 0 · 环境、数据和对照

- [ ] 同步本次工作区中的 `src/`、`configs/SPNv3_baseline_default.yaml` 和两份文档，保留服务器的 checkpoints、数据、已有日志和结果。只同步 git diff 会漏掉新脚本和本地未追踪文件。固定代码版本，记录下列输出和预训练文件来源。若安装 styleaug，使用仓库 `src/style-augmentation-master/style-augmentation-master`。
- [ ] 在同一个 Bash 会话设置环境并做预检。以下假设服务器沿用 README 路径。检查 timm 权重确为 IN-22K→IN-1K 的 224 DeiT III B/16，文件名不能证明来源。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
unset LD_LIBRARY_PATH
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
CFG=configs/SPNv3_baseline_default.yaml
plan() { "$PY" src/tools/plan_spnv3.py "$@"; }
audit() { "$PY" src/tools/audit_spnv3.py "$@"; }
nvidia-smi
"$PY" -c 'import torch,timm,cv2,albumentations as A,styleaug; print(torch.__version__,torch.version.cuda,timm.__version__,cv2.__version__,A.__version__,styleaug.__file__); assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and A.__version__=="1.3.1"'
sha256sum "$CFG" src/utils/models/{tangoPoints.mat,embedding_mean_speedplus.npy} checkpoints/pretrained/{deit3_base_patch16_224_in22k_ft_in1k.pth,deepaugment_cae.pth}
find src -name '*.py' -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum
CUDA_VISIBLE_DEVICES="" "$PY" src/tools/check_spnv3.py
audit --labels synthetic
```

- [ ] 要求 7 项通过。数据根为 `/opt/data/private/SPEED+/speedplusv2`。核实 synthetic 原始 JSON 与 36 列 CSV，训练 47,966 帧、验证 11,994 帧，文件名唯一且不交叉，分辨率与相机一致，11 点独立重投影最大差 ≤0.05 原图 px。0.05 是工程排错容差。若实际划分不同，先查来源及 JSON 版本，禁止按数量裁掉样本。
- [ ] **仅当缺 CSV** 才用下列命令逐个新建。已有文件会拒绝覆盖。HIL 的两个文件仅在锁定模型后按需生成。旧预处理的 test.csv 与当前域名.csv 要区分。原图无需缩放，也无需构建 mask 或离线 style。

```bash
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile synthetic/train.json --labels-only
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile synthetic/validation.json --labels-only
# 测试准备阶段才按需运行
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile lightbox/test.json --labels-only
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile sunlamp/test.json --labels-only
```

## 1 · 预先登记的对照

主假设为 `aj` 可同时减轻两种空间错位。固定 seed 2025、2026、2027。每个 seed 用相同的 synthetic 划分、训练长度、GPU 型号和运行库。对照基于当前 align_k2。已发布的 `zznet_baseline` 历史值 0.06139 / 0.08228 只做参照。

| 组 | 相对 base 的唯一变量或组合 | 预期可观测变化 |
|---|---|---|
| base | 当前模板，折返开启，KEEP_KEYPOINTS=False，clip=1 | 复核当前版本方差 |
| r | DATASET.ROI.REFLECT_KEYPOINTS=False | 裁剪与 base 相同，仅改变出框监督，保留重叠高斯尾部 |
| a | AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True | CAE 第 5 号仍抽中，跳过全通道翻转 |
| j | DATASET.ROI.KEEP_KEYPOINTS=True | 编码前出框数为零，测试裁剪不动 |
| aj | a+j，预先指定的主候选 | 验证两种标签错位能否叠加改善 |
| f | AUGMENT.DEFAULT_FLARE=True | 默认白光半径 400，中心仍在 GT 框 |
| b | MODEL.HEAD.VITPOSE_DECONV_BIAS=False | 两层共减少 256 参数 |
| c | TRAIN.CLIP_GRAD_NORM=0.0 | 关闭裁剪，保留梯度统计 |

每个实验使用 `SPNv3_baseline_v6_<组>_261213_seed<种子>`，共享模板加命令行覆盖。固定 448、σ=2、UDP、k2、LN/GELU、AdamW、eps 1e-4、30 epoch、batch 32、BF16、首轮线性 warmup 后逐轮 cosine。每 5 轮仅用 synthetic 的 37 个 batch 选最低 final_pose 的 model_best，同分保留早轮。报告权重始终为 best，记录 epoch，不能看 HIL 选 epoch。模型选择沿用项目约定，论文未明确给出该规则。

## 2 · 主实验

若服务器仍有 noreflect 的 best，可优先补测缺失的 sunlamp，先确认该域 CSV 与评测版本。历史单次结果仅供排查，不并入新的三次均值。

```bash
OLD=zznet_baseline_noreflect_261212
REPLAY=SPNv3_baseline_v6_replayr_261213
if [[ -f "checkpoints/$OLD/model_best.pth.tar" && ! -e "results/tables/$REPLAY" ]]; then
  "$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$REPLAY" TEST.MODEL_FILE "$OLD/model_best.pth.tar" \
    DATASET.ROI.REFLECT_KEYPOINTS False TEST.TEST_CSV sunlamp/labels/sunlamp.csv VERBOSE False
  audit --runs "$REPLAY" --domains sunlamp
fi
```

- [ ] 先预览，再运行首个 seed。完整方案在原四组之外加 r。若只排查折返，优先做 base/r/j 三组各三个 seed，下面的 ARMS 改为 `(base r j)`，跳过 aj 集成与交互分析。不能用 END_EPOCH=1 的结果续跑 30 轮，调度不同。

```bash
ARMS=(base r j a aj)
plan train "${ARMS[@]}" --seeds 2025
plan train "${ARMS[@]}" --seeds 2025 --execute
```

- [ ] 检查 `logs/<EXP>/train_*/train_rank0.log`、同目录 config.txt 和 `results/tensorboard/<EXP>`。首轮约 1,498 步，实际输入 47,936 张，末 30 张由 drop_last 丢弃。检查预训练完整加载、参数 86,277,259、无 HIL probe、loss 与范数有限。`CAE latent counts` 合计约 23,968，第 5 号约 2,663，a/aj 的 skip_global_flip 应为 True。j/aj 的 `RoI outside before target encoding` 应为 0，base/a 应有出框。检查 `train/clip_fraction`。计数长期为零或形状不符即先查数据流。
- [ ] 若损失非有限、批次数错误、预训练不符或合成验证显著异常，暂停排错。不要静默减 batch 或更换预训练。正常时补齐两个种子。

```bash
plan train "${ARMS[@]}" --seeds 2026 2027 --execute
```

- [ ] 每个 seed 保留 model_best、model_final、checkpoint 和配置。按历史每次约 5.5 小时，三组 9 次约 49.5 GPU 小时，完整五组 15 次约 82.5 GPU 小时，另计测试。完整方案建议预留至少 40 GB 磁盘。训练中断时只在同一实验下用原打印命令把 AUTO_RESUME 改为 True 恢复，标记恢复点。正式三次均值尽量用未中断的独立 run。
- [ ] 锁定所选组全部 best 并记录 hash 后再检查 HIL。测试入口始终加载指定文件，集成逐像素平均三个输出。全部 11 点、DARK、plain EPnP，不做阈值筛点、RANSAC、相机拒识、附加 refine 或最坏样本剔除。

```bash
for arm in "${ARMS[@]}"; do
  sha256sum checkpoints/SPNv3_baseline_v6_${arm}_261213_seed{2025,2026,2027}/model_best.pth.tar
done
audit --labels hil
plan test "${ARMS[@]}" --execute
plan ensemble base --execute
if [[ " ${ARMS[*]} " == *" aj "* ]]; then plan ensemble aj --execute; fi
```

- [ ] 每组单模型三次和集成分别审计。路径为 `results/tables/<EXP>/<域>/`。若历史训练仍有独立的 align_k2 权重，可先用下方额外复测核对计分稳定性。不要重复使用历史输出目录。

```bash
report() {
  audit --runs "SPNv3_baseline_v6_$1_261213_seed"{2025,2026,2027}
}
for arm in "${ARMS[@]}"; do report "$arm"; done
audit --runs SPNv3_baseline_v6_baseens3_261213
if [[ " ${ARMS[*]} " == *" aj "* ]]; then audit --runs SPNv3_baseline_v6_ajens3_261213; fi
```

可选的固定权重复测只在目标目录不存在、服务器仍有该权重时执行。预期三域 pose 依次为 0.01119、0.06257、0.10088。超过 1e-4 的差异先逐帧核对 CSV、权重、OpenCV 与 timm 版本，阈值仅作排查提示。

```bash
OLD=zznet_baseline_align_k2_261211
REPLAY=SPNv3_baseline_v6_replay_261213
test -f "checkpoints/$OLD/model_best.pth.tar"
test ! -e "results/tables/$REPLAY"
for split in synthetic/labels/validation.csv lightbox/labels/lightbox.csv sunlamp/labels/sunlamp.csv; do
  "$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$REPLAY" TEST.MODEL_FILE "$OLD/model_best.pth.tar" TEST.TEST_CSV "$split" VERBOSE False
done
audit --runs "$REPLAY"
```

### 先核对折返和异常平移

- [ ] 逐 seed 记录 r−base 和 j−base 的两域差值及三次均值。base 与 r 的编码前出框率应接近，j 应为零。r 改标签，j 改采样，避免合并为 jr。r 即使没有收益，也不能据此排除 j。不要只按 lightbox 排名。
- [ ] audit 的 `tail_contribution`、`t_only_contribution`、`other_contribution` 之和应等于全域 pose。第二项专查 eR ≤ 30° 且 t* > 1 的帧。检查 `t_norm_p99`、`t_norm_max` 和 `t_max_filename` 对应的峰值、DARK 与重投影误差。历史文件缺 filename 时仅报告零基行号 `t_max_index0`，不可直接跨 run 配对。

## 3 · 扩展实验与失败定位

- [ ] 主实验未达标时，单独执行 f、b、c，对比同 seed 的 base。如果 base 从未触发裁剪则省略 c。c 遇到非有限梯度即停止并记录。以下是三组均执行的命令。需要省略时从所有命令移除对应组。

```bash
plan train f b c --execute
plan test f b c --execute
for arm in f b c; do report "$arm"; done
```

- [ ] 若需验证交互，预设 ajf 对 aj、ajb 对 aj。ajf 检验默认光斑是否缓解亮斑失败，ajb 检验偏置作用在纠正空间错位后是否保持。训练与测试都保持三 seed。对已看到 HIL 的追加试验标记探索性，保留所有负结果，不能把多轮选择后的最佳数当作独立盲测。

```bash
plan train ajf ajb --execute
plan test ajf ajb --execute
plan ensemble ajf ajb --execute
for arm in ajf ajb; do
  report "$arm"
  audit --runs "SPNv3_baseline_v6_${arm}ens3_261213"
done
```

- [ ] 使用 per_sample_performance.mat 的 filename 在同域配对。先比较每 seed 的 pose、q_deg、t_norm、median、p95、fail30、fail150、最大值和尾部贡献。计算 a−base、j−base、aj−base 和交互 aj−a−j+base，负值表示降误差。再比较 peak_error_px、dark_error_px、dark_step_px、reprojection_px 的中位数与 P99。若整数峰已经错，优先查标签或增强。若整数峰正常但 DARK 步长大，查局部曲率。若点误差小但位姿误差大，查 3D 点序、畸变、深度和 EPnP 条件。保留异常帧参与计分。
- [ ] 计划工具遇到已存在的训练目录或测试结果会停止。局部任务中断后只补缺失的组和种子。测试缺单域时仿照 REPLAY 的独立命令显式指定原 best 和该域，带上训练时的对应开关，尤其 b 的无 bias 结构。不要覆盖已产出的域。

## 4 · 验收与记录

| 表 8 目标 | lightbox pose / q* ° / t* | sunlamp pose / q* ° / t* |
|---|---|---|
| B，三个独立模型均值 | 0.051 / 2.183 / 0.013 | 0.079 / 3.612 / 0.016 |
| B†，同三模型热图集成 | 0.047 / 2.033 / 0.012 | 0.074 / 3.400 / 0.015 |

- [ ] 每次完整覆盖 synthetic 11,994、lightbox 6,740、sunlamp 2,791，reject=0，无非有限值。逐帧 final_pose 等于阈值处理后的旋转弧度加归一化平移。audit 检查保存的分量、预测形状及汇总，不能替代原始标签与预测逐帧重算。
- [ ] 以未舍入均值比较。两个 HIL 域 pose 均不高于相应表值，才记录为 pose 追平。分量也均达到才称全部指标追平。三 seed 报总体标准差和各 seed 原值，B† 另列。论文 B 的 pose 标准差两域都是 0.003，仅作波动参考。不得用三次最好值替代均值。
- [ ] 每个新 run 归档至 `experiments/<EXP>/` 的 config.yaml、metrics.csv、notes.md，按 experiments/AGENTS.md 记录，配置含 CLI 覆盖，注明评估版本、数据 hash、最佳轮次、GPU 与依赖。历史目录不改。若未达标，列出剩余差距、尾部贡献和下一轮待证假设。
