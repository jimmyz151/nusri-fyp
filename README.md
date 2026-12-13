# 基于热图的航天器位姿估计网络

本项目以 SPEED+ 为 benchmark，用热图做航天器位姿估计。主线是 **zznet-S-baseline**：以 SPNv3-S 为参照，先追平它的架构和表 8 指标，再谈改进。路径是单阶段 ViT + 热图 + PnP。

`final_pose = eR_HIL [rad] + eT_norm_HIL [-]`，越小越好。协议固定 strict spnv3：全部热图峰值、Huang UDP（像素间隔尺度 + DARK）、plain EPnP，不筛点、不拒识、不用 RANSAC。

## 当前状态

- 口径：一次训练、一个权重（第 30 轮 `model_final.pth.tar`）、每域前向一次，直接对表 8。
- **主指标是旋转误差 E_q\***。GT RoI 下平移在构造上被裁剪框决定，论文同样只报 E_q（§6.2.2）；E_pose* 并列记录，E_t* 不作判定。
- **三个独立 seed（2025 / 2026 / 2027）已全部跑完并登记**，每 seed 30 轮、`model_final`、三域零拒识。三 seed 均值：

| 域 | E_q*（度，主指标） | vs 论文 | E_pose*（并列） | vs 论文 |
| --- | ---: | --- | ---: | --- |
| lightbox | **3.088 ± 0.106** | +1.44%，+0.19σ（论文值在噪声内） | 0.0715 ± 0.0029 | +3.6%，+0.62σ |
| sunlamp | **4.062 ± 0.090** | **−7.1%，优于论文**（t=−6.0） | 0.0916 ± 0.0003 | **−5.6%，过线** |
| synthetic（诊断） | 0.601 ± 0.005 | 表 6 的 0.47 仅作软参照 | — | — |

- 判定：**sunlamp 两指标都优于论文；lightbox 主指标与论文统计上不可分（t=+0.72），但点估计高 1.4%，严格 `≤` 判据不成立。** 按旋转口径记为「复刻达成，lightbox 略高于论文 1.4%」。
- 均值被尾部撑起：`>10°` 的帧只占 3.9%，却贡献了约 43% 的 E_q；lightbox 中位数只有 1.39°。尾部翻转是下一个要打的方向。
- 三 seed 热图集成（论文 †，仅诊断）已跑：lightbox E_q **2.816**、sunlamp **3.725**，比单模型均值各降 8.8% / 8.3%，两域都压到论文 S 行以下；命令是 `run_s ensemble --execute`，数字不进入表 8 主口径。
- 本线跨 seed std（lightbox E_q 0.106、sunlamp 0.090）明显小于论文的 0.234 / 0.314，三 seed 更一致。
- 训练期验证切片偏易 19–23%，只能横向比；验收数字一律来自全量测试。
- 完整记录见 [experiments/zznet-S_baseline_v1_261213/](experiments/zznet-S_baseline_v1_261213/)（待登记）。

| 域 | 样本数 | E_q*（度，主指标） | E_pose*（并列） | 归一化 E_t*（并列） |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | 3.044 ± 0.234 | 0.069 ± 0.004 | 0.016 ± 0.001 |
| sunlamp | 2,791 | 4.371 ± 0.314 | 0.097 ± 0.006 | 0.020 ± 0.000 |

验收判据和服务器流程见 [TODO.md](TODO.md)，实现审查见 [review.md](review.md)。

## 架构

| 组件 | 配置 |
| --- | --- |
| 骨干 | DeiT III ViT-S/16，IN-22K→IN-1K 224 权重，448 前向，28×28 patch token |
| 解码头 | ViTPose 风格：k4 / stride 2 / pad 1，128 mid 通道，无偏置，LayerNorm + GELU，1×1 输出 |
| 热图 | 11×112×112，σ=2，UDP 编码，DARK 亚像素解码 |
| 输入 | 448×448 keypoint RoI，训练 1–1.5× 加 ±10% 中心抖动，测试固定 1.2× |
| 参数量 | 22,725,003（骨干 21,674,496 + 头 1,050,507），对应论文约 22.7M |
| 训练 | AdamW 1e-3 / wd 1e-4 / ε 1e-4，warmup 1 + cosine，30 epoch，batch 32，BF16 |
| 增强 | RC_mix → DeepAugment CAE（p=0.5，按图重抽权重 p=0.05，shift-only 分支 8）→ Ghiasi 风格（p=0.5）→ 表 1 十选五 → ImageNet 归一化 |
| 监督 | 训练标签关闭 RoI 折返（`REFLECT_KEYPOINTS=False`）；σ=2 高斯，空间求和、点和 batch 平均 |

k4 是为了和论文 22.7M 对齐；k2 在相同无偏置配置下只有 21,938,571，对不上表 8。头随机初始化由 `VITPOSE_INIT='vitpose'` 固定为 std=0.001。完整依据见 [review.md](review.md)。

## 环境

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/zznet
$PY -c "import torch, timm, cv2, albumentations; print(torch.__version__, torch.cuda.is_available())"
```

虚拟环境是 `/opt/data/private/venvs/zz_fyp`（`--system-site-packages`）。依赖见 `requirements.txt`。SPEED+ 在仓库外的 `/opt/data/private/SPEED+`，只允许训练/测试进程加载，agent 不直接打开图像、mask 和标签。

S 预训练权重默认用服务器已有的 `.pth`，代码校验 SHA-256；可选 timm `.safetensors`，两条路径不能混用：

```bash
sha256sum -c <<'EOF'
7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f  checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
EOF
```

## 训练与测试

编排脚本默认只打印命令，加 `--execute` 才执行，并在每个测试目录写入 `single_model.json`。不要直接复制打印出来的子命令，否则会跳过记录步骤。

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/zznet
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
run_s() { "$PY" src/tools/zznet_s.py "$@"; }

run_s train --seeds 2025            # 预览命令
run_s train --seeds 2025 --execute  # 正式训练
run_s test --domains lightbox --execute
run_s report                        # 只读汇总
run_s ensemble --execute            # 仅诊断：三 seed 热图集成（论文 †），不进 report
```

直接调用入口也可以，但需要自己保证目录和记录：

```bash
$PY src/train.py --cfg configs/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 SEED 2025 AUTO_RESUME False VERBOSE True

$PY src/tools/test.py --cfg configs/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 VERBOSE True \
  TEST.MODEL_FILE zznet-S_baseline_v1_261213_seed2025/model_final.pth.tar \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
```

- 测试默认权重：`vitpose_vits16` 是 `model_final.pth.tar`，历史 B 配置仍是 `model_best.pth.tar`。
- 单卡 `CUDA_VISIBLE_DEVICES=0`；`DIST.MULTIPROCESSING_DISTRIBUTED` 保持 `False`。续训保留原 `EXP_NAME` 并去掉 `AUTO_RESUME False`。
- 训练标量写在 `results/tensorboard/<EXP>/`；测试结果写在 `results/tables/<EXP>/<域>/`。
- TensorBoard 默认只写关键曲线；需要全部标量时在训练命令末尾加 `TRAIN.TENSORBOARD_ALL True`。

```bash
env -u LD_LIBRARY_PATH tensorboard --logdir results/tensorboard \
  --port 6006 --bind_all --reload_interval 5
```

端口 6006 被占用时换 `--port 6007`。只贴当前实验用
`--logdir_spec 当前:results/tensorboard/<EXP>`。服务器上先开 SSH 隧道再在本机看：
`ssh -L 6006:localhost:6006 <server>`，然后浏览器打开 `http://localhost:6006`。

## 目录

```
configs/        实验配置。zznet-S-baseline.yaml 是主线配置
src/            模型、数据、训练、测试与工具
experiments/    每次运行的 config.yaml、metrics.csv、notes.md
docs/history/   旧计划、审查、归档配置与 B 线成绩，只读
```

`checkpoints/`、`logs/`、`results/` 不入库。

## 历史

B 线（ViT-B/16）、SPNv2 各方向和历史分支的成绩与结论已移到
[docs/history/README-B-line_261213.md](docs/history/README-B-line_261213.md)，
只作经验参考，不是本主线的验收对象。旧配置在 `docs/history/configs/`，
旧 EfficientDet / ConvNeXt / 分割 / ODR 代码已删除，B 线权重不再保证重放。
