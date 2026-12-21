# 【ACTIVE】2026-12-20 20:14 蓝牌金注本地 v5 交接

当前主线为本机 Forkei，从零训练入口 [train.py](train.py)。先读 [AGENTS](AGENTS.md)、[README](README.md)、[规则](RULES.md)、[掩码与 CPU 验收](MASK_CHECK_2026-12-20.md)、[实战技巧清单](SKILLS_2026-12-20.md)。旧交接已核验原文件摘要后按文件名归档，禁止读取 STALE 正文。

## 12 月 20 日深夜 · 全速窗口（进行中）

妹妹授权本机跑满。新增 \	rain.py --full-speed\（与 \--adaptive\ 互斥）：\
ight_pace.FullPace\ 去掉每微批 \	orch.cuda.synchronize()\、温度轮询、冷却等待和占空比睡眠；\
ight_train.prepare(full=True)\ 把生成的 \	rain_v3.py\ 改为 \rom night_pace import FullPace as Pace\ 并保留停止、截止、\esguard\ 内存/commit 检查与每小时检查点；监管进程每约 2 秒的 \
ight_host.check\、RAM/commit/VRAM/磁盘/电源及紧急温度阈值（CPU 连续两次 ≥95°C、GPU ≥68°C、RAM <1.15 GiB 等）不变；不再设置 \BALATRO_QUIET_START\，不再等待启动前 45 秒和 GPU 利用率门槛。保留共享锁、\share_desktop()\ 的 CPU 亲和性（\[4..11]\，留 2 个物理核给桌面）和 below-normal 优先级。README 第 17 行已记录该开关。测试：\	est_local_night.py\ 新增 2 项全速用例；CPU-only 回归 \	est_local_night.py test_night_safety.py test_independent_start.py test_order_guard.py test_joker_timing.py\ 加 \	est_policy_desc.py test_manual_order.py test_policy_control.py\ 117 项及 42 子测试通过，\policy_audit.py --scan .\ 通过，\py_compile\ 通过。

新目录 \R = ../work/Forkei-BalatroAI/engine-py/runs/bg-local-1220-full\。23:44:25 启动监管，23:44:29 起训练（PID 11672，监管 11172），截止 2026-12-21T07:44:25+08:00。启动参数 \-B -s -X utf8 -u train.py bg-local-1220-full --until 2026-12-21T07:44:25+08:00 --descriptors --public-aids --full-speed\，\plan.json\ 确认 \ull_speed=true active_limit=1.0 admission_seconds=0 cpus=[4..11]\，\config.json\ 确认 \public_aids=true draw_lookahead=false descriptors=true self_branch_weight=0.1\，冷启动未加载旧权重。23:46:39 已 59 次更新 120,832 步，约 2.0 秒/次（~1,000 sps），监管读数 RAM 2.74 GiB、commit 3.90 GiB、CPU 75°C、GPU 45°C。全速下不写 \gpu.csv\（温度只在 supervisor.json 的 resources 里）。旧 \g-local-1220-aids3h\ 的 STOP、thermal.flag、权重与日志保留未动；杀戮尖塔三个进程（24812/7928/26864）未动。禁止重复启动、延长或清 STOP；需提前停止写 R/STOP。若 RAM 再触发 \SafetyStop\，如实记录原因，不擅自关其他程序或下调阈值。
## 12 月 20 日晚第二轮 · 公开辅助与跨阶段反馈

原 bg-local-1220-rules 已按要求写 STOP，19:56:23 监管记录 stopped，末行 38 次更新、77,824 步、5,417 局、0 通关。保留既有目录、权重和停止标记。以下优先于下方旧启动记录。

新目录 `R = ../work/Forkei-BalatroAI/engine-py/runs/bg-local-1220-aids3h`。20:11:38 启动三小时窗口，20:14:03 监管启动训练进程，截止 23:11:38 +08:00，含等待和冷却。检查 R/exit.json、supervisor.json、status.json、progress.csv、outcomes.csv 和 branch_feedback.csv。禁止重复启动、延长、改运行依赖或清理 STOP。仅需提前停止时才写 R/STOP。

构建和输入边界详见 [RULES](RULES.md) 顶部。E 为 Forkei 的 engine-py。独立 `E/target/aid-1220/Scripts/python.exe` 使用新 release 扩展，SHA256 274C2541B082CF96454F687EFA9118E508336A5CDE177B8207FAAC99970A8D66。启动参数 `-B -s -X utf8 -u train.py bg-local-1220-aids3h --until 2026-12-20T23:11:38+08:00 --descriptors --adaptive --public-aids`。本轮授权仅三小时。13 份冻结源码摘要一致，config 确认 public_aids、跨阶段回传和 0.1 分支开启，多次弃牌前搜关闭。CPU 模拟、CUDA FP16 更新，7,269,324 个参数。未加载旧权重。

验证包括新构建下 Python 测试 118 项及 42 个子测试，10 条 PyTorch 嵌套张量警告。Rust 库及 public_aids 测试 6 项通过，扩大全手牌搜索和加入顺子前另有 goal 25 项、manual_order 5 项通过。源码扫描、知识清单、116 文件补丁基于固定上游的临时索引正反向、工作区反向检查均通过。补丁 SHA256 10ac2881be791795a82be42399176ab1cd28aa801680f5dc0258eb67f9243beb。未提交、推送或修改真实暂存区。

20:15:33 已有两次更新 4,096 步和 latest.pt，268 局全部结束于第一底注，1 局实际清盲，75 局首底注连跳，0 通关、截断或回退。终局回报 191 种，322,082 条有效补抽候选、2,843 个可用手牌搜索结果、多弃前搜 0 条，小丑搜索在训练局尚无可用结果，合成测试已验证。第二次更新有 3 条可用分支反馈。仅说明管线在运行，尚不能判断行为改善。

训练结束后以逐局数据核对实打清盲率、第一底注连跳、商店访问和最大底注，分早晚等样本区间统计。shops 含开包后回店。未做独立通关评测，历史模型部分曾用自动排序和预览先验，不可直接归因赌博。在运行中仅做日志复核。

## 12 月 20 日晚第一轮（已停） · 公开规则输入

**已完成**　本轮已获本机 CPU、GPU 高负荷授权。在 `E = ../work/Forkei-BalatroAI/engine-py`，新目录 `R = E/runs/bg-local-1220-rules`。19:39:52 启动监管，19:40:41 通过连续 45 秒准入并启动子进程。未指定时长，本次取两小时含等待，21:39:52 +08:00 截止，不自动重试。先看 R/exit.json，再看 supervisor.json、status.json、progress.csv、console.log，不得重复启动或在运行中改依赖。提前停止用 R/STOP。旧 quiet 已结束，旧的本轮禁用 GPU 说明已由新授权取代。

主库追加未提交改动 train.py、night_pace.py、test_local_night.py、tools/midas_order_test.rs、README、实战技巧清单与本交接。旧权重、旧环境、旧运行记录均保留。正式扩展在 E/target/local-1220-release 下，SHA256 `C0D56EA39D3AE7EF4BF5243CD22DE1DF5628CBAD4D3331AD399AE284F939AE6F`，STRICT_ACTION_MASKS 为真，POLICY_ONLY_ABI 为 1。

**实际命令及结果**　E 下 `cargo build --lib --features extension-module --release --offline --locked -j 1` 退出 0。主库下用 `$py = "$e/target/local-1220-release/Scripts/python.exe"`、PYTHONPATH 指向 E/python，测试禁用 CUDA，单线程。`& $py -B -s -m pytest -q --tb=short -p no:cacheprovider test_local_night.py test_night_safety.py test_independent_start.py test_order_guard.py test_joker_timing.py "$e/python/tests/test_policy_desc.py" "$e/python/tests/test_manual_order.py" "$e/python/tests/test_policy_control.py"` 退出 0，115 项及 42 个子测试通过，9 条 PyTorch 嵌套张量警告。`& $py -B -s policy_audit.py --scan .` 退出 0。新增 Rust 单测用 rustc --edition=2024 --test 链接本地 debug 引擎，编译与运行均退出 0。黄金 J、Q、K 两序同分，但只有吸血鬼在前时弃牌堆中仍是黄金牌。

训练在可见本机 GPU 的新进程执行 `& $py -B -s -u train.py bg-local-1220-rules --until 2026-12-20T21:39:52+08:00 --descriptors --adaptive`。无父本、无续训，蓝牌金注全解锁，训练种子 20、环境起点 2000000，64 环境 × 32，微批 128。CPU 一个物理核做模拟及同策略分支，CUDA FP16 训练。保留公开即时估分、分支反馈 0.1、移动零时间和各 8 步摆位预算。R/audit_forced_play.json 通过。R/config.json、train.log 确认加载 277×386 物品及 31×41 盲注公开描述表，7,241,528 参数。没有接入显式补抽概率、教师动作或专门的技巧奖励。自适应工作时间占比上限冷机头 90 秒 12%，随后至多 26%，热时降至 6% 或 3%，保留原冷却、停机及共享锁。此占比不等于设备利用率。

**未验证**　最终退出、独立通关及策略学会换序均要另核。相较 quiet 还改变了掩码修复、节流和训练时长，不能归因于描述表。下一条可执行步骤是检查 R 的实际进度及最终退出，在结束后固定权重摘要，另建留出对照。现有 local_mask_probe.py、skill_probe.py 锁定 quiet 的文件及摘要，不要直接当成新模型的结果。优先按相同公开估分与决策预算记录跳盲、首盲清除、非移动步数、撤回换位、非法动作、截断、通关，再查下列专项。不得把训练滚动统计当独立胜率。

**实际训练快照**　19:42:19，R/status.json 为 training，progress.csv 两次更新共 4,096 步、268 个训练回合，前两行 fallback、ep_trunc、ep_win 均为 0。已见 checkpoints/latest.pt，未核对其中步数。plan.json 的 12 份冻结文件摘要复核全部通过。branch_feedback.csv 首轮先计基础耗时，分支预算为 0。第二轮尝试 5 次，得到 5 条可用反馈，共 40 个模拟步，耗时 0.237 秒，预算 0.246 秒，另有 11 次因预算跳过，未超时。这只确认分支已工作。

**上一轮对照**　quiet 的 progress.csv 末行 episodes 累计 20,273，136 行 ep_win 最大值为 0。逐行求和的手牌换位 88,330 次、立即换回 1,300 次，小丑换位 41 次、立即换回 17 次。立即换回只是一项行为指标，不能等同于全部无效操作。该轮 branch_feedback.csv 尝试 443 次、可用 383 次，预算跳过 1,733 次、超时 9 次。不要把分支次数当作通关局数。

## 工作区与证据

主仓库 main 基线 `d682b88b7fd82edd1874cbf1c12ae841879dcac5`，比本地 origin/main 领先 5 个提交，未联网刷新。本轮未提交、未部署、未推送。接手前 27 条未跟踪记录均保留，含旧报告、实验目录和日志。不要清理或批量暂存。

Forkei 固定 `227a83b75a53a277c4aeac2636b6c3f3a01fe823` 加本地补丁。接手前已有大量改动。本轮在 engine-py 下修改 src/core.rs、src/lib.rs、python/policy.py、python/evalkit.py、python/tests/test_policy_control.py、tests/hand_size_zero.rs、tests/manual_order.rs。主库更新 patches/blue-gold.patch、README、RULES、交接、阅读标记和 test_walter_draw.py，新增 local_mask_probe.py、skill_probe.py、test_joker_timing.py 及上述两份报告。补丁覆盖 113 个文件，已在临时索引验证正反向和工作区反向。真实索引未改。具体摘要、复核命令和退出码见验收报告。

**本机执行注意**　原 .venv 的扩展没有替换。旧扩展缺 STRICT_ACTION_MASKS，当前策略会拒绝。此前 CPU 验收使用 `../work/Forkei-BalatroAI/engine-py/target/accept-1220-strict/Scripts/python.exe` 调试构建。不要用调试构建报告正式速度。晚间训练使用上列独立 release 构建。不得改动旧权重、STOP、存档和冻结代码。

## 交接事项逐项核销

| 状态 | 原任务及本轮追加 | 判断依据 |
|---|---|---|
| 已完成 | 核查本地从零启动与结束 | bg-local-1220-quiet 的 exit.json、supervisor.json 均在 09:22:03 记录 deadline。136 次更新，278,528 步。12 份冻结代码摘要通过。eval.csv 只有表头，训练滚动统计独立保留 |
| 已过时 | 等待该轮启动、按旧心跳判断仍在运行 | 09:21:20 的 status.json 早于最终退出记录。原截止时间已到，不重启 |
| 已过时 | Walter 看门狗续训和正常退出后 WH 配对 | 两次热停，累计第 6 批，未满足正常退出前提。02:31 已切回 Forkei，现行 AGENTS 禁止默认启动。历史 44/384 与估分辅助 213/384 不属于本地成绩。保留停止标记，不对外操作 |
| 已过时 | 自动排序、预览偏置旧父本、教学和 20 份旧短训权重续用 | 现行自主决策约束及 [分档记录](POLICY_ONLY_2026-12-20.md) 已替代旧路线。旧资料只作历史证据 |
| 已完成 | P0 活跃空掩码与批量、统计链 | 倒吊人耗尽包内手牌原先被算作截断并重置，现显式报错。合法预算截断仍有效。执行前整批预检，执行后异常中止本批，不假设可回滚 |
| 已完成 | P1 已发手牌的塔罗包、幻灵包动作 16 | 调用底层合法性并同步手牌预算。其他包、无牌、单牌、非法槽位、必选牌、预算有回归。没有补出牌或强制跳包 |
| 已完成 | 旁观分支历史一致性和本轮启动合同 | 原配对 a、b 各臂 8,192 步，两组非移动分别 5,233、5,053。旧结果早于预检修订。新代码双臂冷启动命令仅反馈权重不同，CPU 自检 8 次决策，未做梯度更新 |
| 已完成 | 权重小样本与摆位复测 | 本地 latest.pt 在新环境 TST96000–96007 共 89 个合法动作，清盲、通关、截断、回退均 0。无可移动小丑机会。蓝图与头脑风暴有效/失效 4 个合成局面均可移动、首选弃牌，无立即循环。长期循环和熟练度未验证 |
| 已完成 | 成长、控分、蓝蜡和黄金牌技巧首轮建档 | 19 个合成条件、69 次自主决定。巴士与吸血鬼、石头底牌、迈达斯面具、飞溅和控分共 18 项机制用例通过。概率模块 6 项通过。未将样例变成策略答案，未在 KNOWLEDGE 勾选掌握 |
| 已完成 | 881 花色交换及实得复核 | 10 个合成条件、40 次决定，脚本 --settlement 退出 0。黄金 2 在两个位置都被留到结算，4/4 多得 3 元。蓝蜡只在槽 1 留下，2/4 获得水星。不能断言有主动找牌能力 |
| 未完成 | 反馈权重 0 与 0.1 同种子、同墙钟、多局独立留出比较 | 晚间只启动 0.1 权重单臂。配对时两臂都要计算分支，分别记探索成本和推理成本。family_pilot 现有等更新数不能直接宣称等墙钟 |
| 未验证 | 正式通关率、主动控分搜牌、培养成长小丑、长期复制链、动态信息隔离全覆盖 | 8 局没有胜率外推能力。一次弃牌、ID 敏感性或机械计分正确均不足以证明掌握。没有运行原版、完整 Rust 套件、正式构建测速或 GPU 故障注入 |
| 未接入 | 主线显式补抽分布、实时摆位搜索 | 当前读取公开库存和即时分数。walter_draw 的概率程序只作独立参考，不导入外部模型、表征、对局或标签 |

## 下一轮优先级

1. 在独立于 880、881 的局面，对照有无空消耗栏、蓝蜡和黄金牌的剩余数量与过盲压力。保持估分条件和补抽预算相同，记录实际收入、星球种类、手数、弃牌与清盲。沿用 [skill_probe.py](skill_probe.py) 的公开观测和 8 步上限。先检查程序会拒绝旧扩展。测试不强迫出牌，不以手工偏好覆盖动作。区分自然出牌和原版必选目标。
2. 单列巴士已有成长量和石头人头移除增强的对照，复查网络能否按条件换序。继续记录无效换位、撤回和非移动吞吐。TST96000–96007 已用于诊断，不再作为全新选型集。
3. 仅在后续允许训练且散热充足时再做配对反馈实验。从零、相同种子、相同公开估分、相同时间，另报步数与裁剪策略。共享电脑保留两个物理核心，低优先级，不开第二个常驻任务。单一对照不得同时改变概率输入与分支反馈。

本机只读复核可在 BalatroAI 下运行下列命令。当前报告已有结果，未改源码时无需反复运行。

```powershell
$e=(Resolve-Path ../work/Forkei-BalatroAI/engine-py).Path
$py="$e/target/accept-1220-strict/Scripts/python.exe"
$env:PYTHONPATH="$e/python"
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:RAYON_NUM_THREADS='1'
& $py -B -s skill_probe.py
```
