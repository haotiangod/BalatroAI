# 【ACTIVE】2026-12-21 蓝牌金注严格掩码主线交接

> **2026-12-22 换机中断状态：** 按用户要求立即中止自动计算任务；最新现场、上传边界、成果与未完成问题见 [TRANSFER_2026-12-22.md](TRANSFER_2026-12-22.md)，后续执行清单见 [TASKS.md](TASKS.md)。

核验时间：2026-12-21（北京时间晚间复核）。  
本文件取代此前的 active 交接；旧版已保留为 [STALE_HANDOVER_2026-12-21.md](STALE_HANDOVER_2026-12-21.md)。`STALE_*` 和其他旧报告只作历史资料，不是当前状态依据。

本轮完成范围：核对最近一次训练现场与进程边界；确认纯终局奖励契约及相关审计/回归已落地；复跑关键回归；完成新一轮联网检索并更新研究文档；归档旧交接并重建本文件。**本轮没有启动任何小丑牌训练，没有删除或改写运行目录、权重、STOP/thermal 标记，没有回滚既有未提交改动。**

阅读顺序：先读 [AGENTS.md](AGENTS.md)、本文件、[README.md](README.md)，再按需读 [EXTERNAL_RESEARCH_2026-12-21.md](EXTERNAL_RESEARCH_2026-12-21.md)、[RULES.md](RULES.md)、[MODEL_HUNT_2026-12-21.md](MODEL_HUNT_2026-12-21.md)。

## 0. 先看结论

1. 项目目标常驻为：**在固定蓝牌（Blue Deck）、金注（Stake 8）、全解锁、玩家可见信息、`POLICY_ONLY_ABI=1`、严格合法掩码自对弈条件下，训练并独立验证整局通关率达到 ≥95% 的蓝金掩码模型。独立胜率只认整局通关率；训练奖励、辅助搜索、外部牌组/赌注或外部模型成绩不计入当前模型成绩。** 该原文已核对存在于 `AGENTS.md`、`BalatroAI/AGENTS.md` 与 `BalatroAI/README.md`。
2. 最近一次训练目录 `work/Forkei-BalatroAI/engine-py/runs/bg-local-1221-aids` 处于 `failed`，原因是 CPU 温度 `95.05°C` 触发 `SafetyStop`，不是正常完成。`STOP`、`STOP.txt`、`thermal.flag`、`thermal_stops.log` 与运行产物均保留，本轮没有重启训练。
3. **跳盲结构性奖励问题已在代码契约中修复**：新基线使用 16 字段纯终局奖励，12 个 shaping/progress 系数全部为 0，通关 `+1.0`、失败 `-1.0`，非终局转移奖励为 0。审计与启动入口会拒绝旧配置或不完整配置。
4. 但旧运行现场仍是旧配置（`live_progress=0.05`、`reward_position_clear=0.05`，且不含 `reward_post_goal_ante` 等新字段），**不能直接恢复该运行或其配置**。
5. 联网检索没有发现符合固定 Blue Deck + Gold Stake + 仅玩家可见信息 + 严格合法掩码口径、且独立验证整局 ≥95% 的公开模型或公开成绩；也没有发现可直接 `load_state_dict` 接入当前 ABI 的公开权重。详见 [EXTERNAL_RESEARCH_2026-12-21.md](EXTERNAL_RESEARCH_2026-12-21.md)。
6. **95% 目标尚未由当前模型或外部结果证明达标。** 当前 checkpoint 与旧运行成绩都不能作为达标依据。
7. `RULES.md` 已把新奖励契约写在开头，并把旧的 `.05 + .05`、回溯每格 `0.1` 明确标为历史/已禁用；`MODEL_HUNT_2026-12-21.md` 已按新一轮检索修正，并指向新报告。

## 1. 运行现场与安全边界

### 1.1 最近一次训练已经停止

运行目录：`../work/Forkei-BalatroAI/engine-py/runs/bg-local-1221-aids`。

- `supervisor.json`：`state = failed`；原因 `SafetyStop: critical temperature: \_TZ.TZ00 95.05 C, GPU 38 C`；时间 `2026-12-21T01:59:20+08:00`。
- `exit.json`：同一失败状态和原因。
- 安全标记：`STOP`、`STOP.txt`、`thermal.flag`、`thermal_stops.log` 均存在。
- `progress.csv` 最后完成 update `19`，global step `38,912`。
- `checkpoints/latest.pt` 仍为 `87,946,801` 字节。
- `outcomes.csv` 共 `2,687` 行：`won=0`；`final_ante=1` 有 `2,686` 局，`final_ante=2` 有 `1` 局；`max_ante` 同样只到 2；累计 `skips=2,084`、`clears=36`；`first_skip=1` 有 `1,358` 局，`second_skip=1` 有 `724` 局。

解释：这只能说明该旧配置、该短训练形成了很强跳盲倾向且几乎不清盲，不能单独推断算法上限，也不能把该权重当成可用基线。

### 1.2 旧配置为什么不能直接续训

旧 `config.json` 的 `env_json` 仍含：

- `live_progress = 0.05`
- `reward_position_clear = 0.05`

且缺少新契约要求的 `reward_post_goal_ante` 等字段。`policy_audit.py` 对该旧运行目录报失败是**预期现象**；不要为了消除审计报错而改写旧运行现场或旧配置。新训练必须使用新目录和完整的新奖励契约。

### 1.3 进程与 Git 现场

- 机器上有其他 Python/PyTorch 进程，其中包含杀戮尖塔夜间训练。**禁止按进程名、Python 路径或脚本名批量终止 Python 进程。** 任何夜间调度必须使用共享锁、逐个核对进程并检查温度/停止标记。
- Forkei 副本 HEAD 仍为 `227a83b75a53a277c4aeac2636b6c3f3a01fe823`。
- 当前工作树保留大量既有未提交改动：按 `git status --porcelain` 可见 Forkei 约 118 项、`BalatroAI` 约 62 项（部分只读路径有权限警告）。这些改动是当前实验基础，**禁止 `git reset`、`git clean`、覆盖未提交文件或删除运行目录**。

## 2. 本轮已落地的代码修复

### 2.1 完整 16 字段纯终局奖励契约

基准位置：`BalatroAI/voucher_train.py` 的 `ENV` 与 `BalatroAI/policy_audit.py`。

- 12 个 shaping / progress 系数全部为 0：`live_progress`、`reward_position_clear`、`reward_blind_base`、`reward_ante_clear`、`reward_boss_extra`、`score_coef`、`money_coef`、`deck_quality_coef`、`step_penalty`、`reward_margin_coef`、`reward_post_goal_ante`、`reward_loss_frac_scale`。
- `reward_blind_scale_with_ante = false`。
- `reward_win_bonus = 1.0`、`reward_loss_fixed = -1.0`、`reward_margin_decades = 1.0`。
- 非终局转移奖励为 0：清盲、跳盲、进度、分数、金额、牌型、牌库质量都不单独给分。跳盲仍由模型自主决定，只通过之后的对局结果影响回报；不追补“跳过等 Boss”的反向套利。

### 2.2 已修改/补齐的入口与测试

- `BalatroAI/voucher_train.py`：`ENV` 升级为完整 16 字段契约。
- `BalatroAI/night_train.py`：在 `resolve_env_args` 后调用 `audit_config(vars(args))`，拒绝旧奖励或非中性 P1。
- `BalatroAI/policy_audit.py`：运行目录、`--env-json`、`--command` 审计均要求完整奖励契约。
- `BalatroAI/test_order_guard.py`：增加完整奖励契约、拒绝非法奖励、CLI 审计与旧最小配置兼容测试。
- `work/Forkei-BalatroAI/engine-py/python/policy.py`：修复 `require_neutral_options`，对嵌套 `env_json` 强制完整契约；保留旧最小 checkpoint 的宽松读取兼容，但不能作为新基线。
- `work/Forkei-BalatroAI/engine-py/python/tests/test_policy_control.py`：新增强制奖励契约与旧 checkpoint 兼容测试。
- `work/Forkei-BalatroAI/engine-py/tests/goal.rs`：新增 `blue_gold_terminal_only_reward_contract_and_reset`。

### 2.3 本轮复跑结果

- `BalatroAI` 下 `python -m unittest test_order_guard test_night_safety`：`Ran 17 tests ... OK`（退出码 0）。
- Forkei `python/tests/test_policy_control.py`：`41 passed`。
- Forkei `cargo test --locked --test goal blue_gold_terminal_only_reward_contract_and_reset -j 2`：`1 passed; 25 filtered out`。
- `policy_audit.py --scan BalatroAI`：`PASS (forced-play source scan)`，退出码 0。
- `knowledge_checklist.py --check`：退出码 0，`KNOWLEDGE.md` 为 827 行。
- 完整 Forkei Python 测试集（`python/tests`）汇总：`307 passed, 22 skipped, 3 failed, 43 warnings`。3 项失败均在 `test_graph_update.py`，与本轮奖励契约改动无关：`test_padding_is_exact_noop_cpu` 是 CPU fp32 梯度相对误差 `4.44e-5` 超过测试阈值 `1e-5`（数值容差）；`test_graph_padding_matches_eager_chunking[small]`、`test_replay_failure_falls_back_mid_batch[small]` 是测试默认 25% 显存预算（约 1.5 GiB）下的 CUDA OOM。本轮未改这些测试或阈值。

补充：`policy_audit.py` 如果把 `work/Forkei-BalatroAI/engine-py` 当作被扫描源码目录，会列出 6 项既有研究/测试/公开辅助代码的 `auto_order`/排序搜索命中（`examples/bench_card_order.rs`、`needle_probe.rs`、`review_probe.rs`、`python/tests/test_manual_order.py`、`src/public_aids.rs` 等）。这些是既有未提交研究代码，本轮未改动，不要在未明确范围时回滚或删除。

### 2.4 补丁快照

- 路径：`BalatroAI/patches/blue-gold.patch`
- 大小：`1,162,871` 字节
- SHA-256：`f50758240c52e75b5730185eea2ee1f860df8b9fee0ae60358a4418715e2d2ca`
- 包含 116 个 `diff --git` 文件；不含 `engine-py/runs`，也不含 `reward_audit_probe_1221.rs`。

## 3. 文档更新

- `BalatroAI/RULES.md`
  - 开头新增“当前奖励契约（2026-12-21 起，终局奖励）”，写清 16 字段、审计入口与回归文件。
  - 历史章节中的 `live_progress=0.05`、清盲再给 `0.05`、回溯每格 `0.1` 已标注“历史/已禁用”，防止被误复制。
- `BalatroAI/EXTERNAL_RESEARCH_2026-12-21.md`
  - 新建完整检索报告：访问日期、搜索来源与词、真实 URL、候选牌组/赌注、胜率口径、样本数、是否搜索/外部模型、许可证、权重公开情况、ABI 与奖励契约、是否能作当前主线起点，以及未完成核验项。
- `BalatroAI/MODEL_HUNT_2026-12-21.md`
  - 标记为已被新报告取代起点建议，修正网络维度（`policy.py` 默认 `d_model=192,n_heads=6`；最近运行 `d_model=256,n_heads=8`），修正 `aermjue`、`Attol8/balatro-sim`、`Attol8/balatro-ai`、AlphaBalatro 等候选事实。
- `BalatroAI/AGENTS.md`、`BalatroAI/README.md`
  - 项目目标原文已核对写入。
- 交接归档：
  - 旧 active 交接已改名为 [STALE_HANDOVER_2026-12-21.md](STALE_HANDOVER_2026-12-21.md)，归档前大小 `21,711` 字节，SHA-256 `8e01e56e5c2a8d1d41174619e1896494a39a8bbd41e14a27557477852dbf8994`。
  - 更早的 `STALE_HANDOVER_2026-12-20.md`、`STALE_HANDOFF_2026-12-19.md` 等原样保留。

## 4. 外部检索结论（最新）

完整证据在 `BalatroAI/EXTERNAL_RESEARCH_2026-12-21.md`；原始快照在 `work/research/2026-12-21/`，上一轮广搜索引在 `work/model-hunt-1221/`。

1. **没有公开模型或公开成绩能在“蓝牌 + 金注 + 仅玩家可见信息 + 严格合法掩码 + 无外部搜索”口径下独立验证 ≥95%。**
2. **没有发现可直接载入当前 `POLICY_ONLY_ABI=1` `BalatroPolicy` 的公开权重**；候选的观测宽度、token 布局、动作空间均不同。
3. 可核实的 Blue Gold 外部对照（口径不同，均不能直接算作本项目成绩）：
   - `Attol8/balatro-sim` `v1.0-paper`（MIT，公开 5 个权重，合计约 116 MB）：Blue Gold `n=64` greedy `12.50%`，risk-gated 2-ply `21.88%`。
   - `PrimalMentat15` / PRNT 相关结果：全牌组金注矩阵 Blue Gold `29.0%`；镜像专训约 `14.2–20.5%`。
   - `happyPydog/AnteZero-16M`：Blue Gold 约 `24%`（无搜索；权重许可与评估独立性仍需注意）。
   - 社区榜单一条 Blue Gold `64.50%`（方法未公开）；Jay solver 选择性搜索 `82.71%`（权重不公开）。
   - `aermjue/balatro-gold-stake-ai`：**黄牌**金注，400 盲测 `61.75%`，且带 Monte Carlo 战斗模拟/机会树搜索；ABI 也不同，只能作跨牌组外部对照。
   - `DYHAI/Joker-Zero`：Blue Endless 的 Ante-8 completion DEV-32 `96.875%`、TEST-256 `92.97%`；不是固定 Blue Gold 整局通关率，且奖励含进度 shaping、ABI 不同，不能作达标证据。
4. 可借鉴的是方法：未动 test 面板 + 固定种子 + 配对检验；`survival-shaping trap` / `synthetic curriculum win dilution` 的教训（与纯终局奖励方向一致）；公开信息集搜索作独立评估/上界工具；每注新鲜种子的门槛设计。
5. 检索不是穷尽式；网络曾出现 TLS/超时，关键页面重试后取得，未下载或运行外部权重。

## 5. 仍未完成的技术项

以下项目**尚未完成，不得在交接中宣称已解决**：

1. **全动作复刻**：原版花色/点数排序、手牌顺序、目标顺序、`Reach` / `RearrangeHand` 语义，以及观测顺序与策略动作空间的一致性，仍需逐项对照验收。
2. **8-3 通关后停止与禁止 9-1 的完整回放验收**：代码路径已有检查记录，但尚未完成新的完整回放验收。
3. **阶段拆分消融**：战斗/开包/经济阶段拆分的因果影响尚未形成消融结论。
4. **`nextgen_modes.py` 实跑验收**：脚本和单测已有，尚未完成正式实跑验收与结果归档。
5. **10 小时自迭代与杀戮尖塔调度兼容**：需要共享锁、进程边界、温度/冷却与总时长安全策略；当前因高温停机尚未进行。
6. **温度与安全阈值复核**：在重新评估是否启动任何短程训练前，必须确认散热、温度阈值、告警与冷却流程。

## 6. 禁止事项

1. 不得修改 `POLICY_ONLY_ABI=1`、绕过严格合法掩码或恢复非法动作回退。
2. 不得恢复外部教师标签、手写动作答案、隐藏信息输入、真实种子/未来牌序。
3. 不得恢复每手/每次出牌的分数奖励、超杀奖励、金额/牌库质量/步数 shaping；新基线坚持纯终局奖励契约。
4. 不得用奖励惩罚或强制动作压制合法跳盲；也不得改成追补跳盲的套利结构。
5. 不得把旧 `bg-local-1221-aids` 的 `.05 + .05` 配置或其 checkpoint 直接当作新基线恢复。
6. 不得删除 `STOP`、`STOP.txt`、`thermal.flag`、`thermal_stops.log`、`checkpoints`、CSV、日志或运行目录。
7. 不得按名称批量杀掉 `python.exe` 或可能属于杀戮尖塔的进程。
8. 不得在温度安全复核与必要回归验收前启动新训练。
9. 不得把 `MODEL_HUNT_2026-12-21.md` 的旧优先结论当成现行授权；以 `EXTERNAL_RESEARCH_2026-12-21.md` 为准，且外部成绩不计入本项目胜率。

## 7. 下一会话建议顺序

1. 读 `AGENTS.md`、本文件、`README.md`；核对运行目录的 `supervisor.json`、`exit.json`、停止标记，以及当前进程/温度，**不要先启动训练**。
2. 复核补丁与关键回归（§2.3），确认新奖励契约、审计和 `policy.py` 兼容逻辑未被破坏。
3. 继续完成 §5 的技术验收：先做全动作/原版排序语义与 8-3 完整回放，再做阶段拆分消融与 `nextgen_modes.py` 实跑。
4. 做 10 小时自迭代前，先完成温度/安全阈值复核、共享锁和杀戮尖塔调度兼容；只在确认安全且用户授权后，用新运行目录和完整新契约启动短程训练。
5. 任何新实验都要固定独立评估口径：只认整局通关率，报告到达底注与清盲数，不混入训练奖励、搜索或外部模型成绩。

## 8. 本地只读/验证命令

```powershell
$py='C:\Users\MI\Documents\ChatGPT\小丑牌\work\Forkei-BalatroAI\engine-py\.venv\Scripts\python.exe'
$root='C:\Users\MI\Documents\ChatGPT\小丑牌\BalatroAI'

& $py "$root\policy_audit.py" --scan $root
& $py "$root\knowledge_checklist.py" --check

$run='C:\Users\MI\Documents\ChatGPT\小丑牌\work\Forkei-BalatroAI\engine-py\runs\bg-local-1221-aids'
Get-Content -LiteralPath (Join-Path $run 'exit.json') -Raw
Import-Csv -LiteralPath (Join-Path $run 'outcomes.csv') | Group-Object final_ante | Select-Object Name,Count
```

注意：对旧运行目录执行 `policy_audit.py <run>` 会因旧 `.05 + .05` 配置失败，这是预期保护，不是待修复的回归。
