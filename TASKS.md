# 【ACTIVE】蓝金掩码模型当前任务清单（2026-12-22 换机）

## 总目标（常驻）

固定蓝牌（Blue Deck）、金注（Stake 8）、全解锁、玩家可见信息、`POLICY_ONLY_ABI=1`、严格合法掩码自对弈，训练并独立验证整局通关率达到 ≥95%。独立胜率只认整局通关率；训练奖励、辅助搜索、外部牌组/赌注或外部模型成绩不计入当前模型成绩。

当前状态：2026-12-22 按用户要求暂停自动计算，等待换机后继续。**完成下列 T1–T5 前不得启动训练。**

## 待办与验收标准

| 编号 | 任务 | 当前状态 | 验收标准 |
|---|---|---|---|
| T1 | 选合法接手模型 / 权重 | 未完成 | 新建 `BalatroAI/model_abi_audit.py`，只读扫描全部 `.pt`，输出 SHA、step、ABI、16 字段奖励、`require_neutral_checkpoint`、state_dict 特征与 `evalkit.load_policy` 结果；对历史权重使用新目录的中性权重 wrapper，记录来源 SHA，只继承权重，丢弃旧 optimizer/teacher/奖励配置；不得改写旧 checkpoint。 |
| T2 | 原版掩码复刻核验 | 未完成 | 依据 `work/balatro-original-unpacked` 原版 Lua 新建 `work/Forkei-BalatroAI/engine-py/tests/original_parity.rs`，覆盖花色、Ace 高低、完整牌型、排序、抽牌顺序、手牌/pack 重排、Death 最右目标、Reach/预算/合法 mask、公开与隐藏信息；实际运行隔离 Cargo 测试并修复真实差异。 |
| T3 | 奖励全链路审计 | 未完成 | 新建并运行 `BalatroAI/reward_chain_audit.py`，核验 `voucher_train.ENV -> night_train.ENV/command -> train_v3.resolve_env_args/SAFE_REWARD -> Rust RewardConfig`；断言 16 字段完整、12 个 shaping/progress 为 0、非终局奖励 0、通关 +1.0、失败 -1.0、默认回退不覆盖，输出机器可读 JSON 并以非零退出表示失败。 |
| T4 | 共享调度与 12 小时窗口 | 未完成 | 新建 `BalatroAI/shared_schedule.py` 与 `test_shared_schedule.py`：跨项目共享锁、STOP/thermal/温度/RAM/磁盘闸门、与杀戮尖塔任务互斥、12 小时总窗口、冷却与超时退出；解决 `night_train.py` 当前 45–36000 秒上限，不得杀其它项目进程。 |
| T5 | 兼容修复与自我验收 | 未完成 | 修复 `local_mask_probe.py` 使其使用合法中性派生 checkpoint；通过 `unittest` 相关套件、`policy_audit.py --scan`、Rust parity 测试、奖励审计和共享调度测试；输出启动命令、PID、窗口、日志和失败现场。 |
| T6 | 启动并验证 12 小时自动化 | 被 T1–T5 阻塞 | 只有实时温度、STOP、内存、磁盘、GPU、共享锁全部通过且获得用户授权后，使用全新运行目录、完整 16 字段契约启动；保存运行目录、命令、PID、窗口、评估与验收记录。 |

## 不可违反的边界

1. 不绕过 `POLICY_ONLY_ABI=1`、严格合法掩码或中性 checkpoint 检查。
2. 不引入隐藏信息、真实种子/未来牌序、外部教师标签或强制动作。
3. 不恢复每手分数、超杀、金额、牌库质量、步数或进度 shaping；不压制合法跳盲，也不追补跳盲套利。
4. 不删除 STOP、thermal、CSV、日志、checkpoint 或旧运行目录；不按进程名批量杀 Python。
5. 不把 `.pt`、CSV、运行目录、原版游戏文件或私有资料提交进 Git。
6. 不另建引擎仓库；所有代码与文档只上传 `https://github.com/haotiangod/BalatroAI`，引擎改动通过 `patches/blue-gold.patch` 承载。

## 已知现场与迁移

详见 [TRANSFER_2026-12-22.md](TRANSFER_2026-12-22.md) 与 [HANDOVER.md](HANDOVER.md)。新机步骤：克隆本仓库 → 运行 `.\prepare_engine.ps1` → 手工复制需要的 `work/balatro-original-unpacked` 与（可选）`engine-py/runs` → 按 README 建环境 → 从 T1 开始逐项验收。