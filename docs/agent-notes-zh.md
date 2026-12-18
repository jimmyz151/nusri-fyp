# 规则入口（中文说明）

本文件不再完整镜像规则，避免与规范正文重复后过时。执行规则以以下文件为准：

- 根 `AGENTS.md`：研究目标、当前对照、四条安全不变量、研究权限边界、文档导航、实验记录原则。
- `docs/zznet-knowledge/README.md`：长期科研知识库入口（中文正文 + YAML metadata + English terms；00_Index … 10_Archive；诊断摘要与代码地图在 `04_Diagnostics/`）。
- `src/tools/diagnostics/`：全部诊断/探针/审计脚本的统一位置（旧 `src/tools/diag_*.py` / `probe_*.py` 已迁移）。
- `docs/knowledge/research-protocol.md`：假设来源、Prior Art 检索与创新性评估、数据职责、协议与解算、指标与统计、目标成本、阶段与消融、规则同步清单。
- `docs/knowledge/server.md`：环境变量、服务器事实、训练/测试/后台命令、TensorBoard 服务器命令、日志路径。
- `docs/knowledge/tensorboard.md`：TensorBoard 标量、面板、图像开关、回填与标注。
- `docs/knowledge/closed-directions.md`：历史方向的 `negative` / `null` / `falsified` / `paused` / `closed` 状态记录，不是永久禁令。
- `docs/review.md`：当前判定、数字、证据边界与风险。
- `src/AGENTS.md`、`configs/AGENTS.md`、`experiments/AGENTS.md`：代码、配置、实验记录规则。
- `.cursor/agents/`：三个合并角色 `research-scientist.md`、`research-engineer.md`、`independent-reviewer.md`。

核心权限：读代码、查历史、重分析已有结果、查论文、提假设、质疑结论、在已授权方法内完善实现设计可自主；启动训练或测试、改评测协议、正式关闭研究方向、锁定最终方法、进入下一阶段须用户确认。四条安全不变量见根 `AGENTS.md`。

`docs/TODO.md` 与 `docs/IDEAS.md` 已删除，研究计划与假设按当前消息和实验记录推进，不依赖固定任务单或假设池。训练验证集按完整 batch 截断为 1,184 帧；官方合成测试为 11,994 帧。GT RoI 不使 `E_t*` 固定为零或恒定；`E_t*` 仍由 EPnP 解出，但不是全图平移定位能力的独立评测，详见研究协议 §1。
