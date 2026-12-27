# zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025

- 结论：相对直接 parent MiDGeom-CADFeedback 同 seed，跨域方向不一致：Lightbox `E_q*` 2.928868° 略高于 2.900746°（+0.028122°），但 `E_t*` 0.01792→0.01599、`E_pose*` 0.06854→0.06711、fail30 61→58 更低；Sunlamp `E_q*` 3.292217°（+0.178660°）、`E_pose*` 0.07315→0.07548、fail30 19→21 更差（仅 `E_t*` 0.01881→0.01802 略低）；Synthetic `E_q*` 0.610675°、fail30 5→4；状态 `mixed`。相对 MiDGeom-H 同 seed 两真实域全指标退化。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-cad-voting.yaml`（MiDGeom-CADFeedback + `CAD_FEEDBACK.READOUT 'voting'`，q 改为 28×28 token 网格二维空间投票；推理保留反馈/投票分支并计入成本）
- 日期：2026-12-27 02:57:26–09:33:16 训练 rc=0（约 6h36m）；09:33–09:46 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,747,278（backbone 21,696,771 + head 1,050,507，训练专用 1,202,988）；训练 Params 23,950,266；FLOPs 48,097,706,726（较 H +22,275 / +27,556,582）；latency 5.734 ms median / 6.419 ms P95（batch 1，1500 frames，`cost.json`；parent CADFeedback 5.620 / 6.688 ms，H 与 MidGeom-B seed 2025 latency `missing`）；推理 peak_mem 124.54 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.928868 | 0.01599 | 0.06711 | 0.8605% (58) | 0 | 6740 |
| sunlamp | 3.292217 | 0.01802 | 0.07548 | 0.7524% (21) | 0 | 2791 |
| synthetic | 0.610675 | 0.00405 | 0.01471 | 0.0334% (4) | 0 | 11994 |

## 结论

- 相对 MiDGeom-H：LB `E_q*` +0.189319°、`E_t*` 0.01530→0.01599、`E_pose*` 0.06312→0.06711、fail30 50→58；SL `E_q*` +0.031194°、`E_t*` 0.01791→0.01802、`E_pose*` 0.07482→0.07548、fail30 19→21；SY `E_q*` +0.014258°、fail30 5→4。相对同 seed MidGeom-B：LB +0.205591° 且 fail30 52→58，SL −0.191656° 且 fail30 26→21，SY +0.025622°；相对同 seed D2-B：LB +0.046664°、SL −0.148859°。相对 README 第一阶段：LB 三项未达线、SL 三项点估计达线；进阶目标 LB 均未达、SL `E_q*` 未达 3.00°（`E_pose*`/fail30 点估计达线）。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025/`。
