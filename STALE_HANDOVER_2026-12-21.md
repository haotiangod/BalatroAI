# 【ACTIVE】2026-12-21 蓝牌金注严格掩码主线交接

核验时间：2026-12-21。  
本文件是在重新检查当前文件、运行目录、配置、源码和奖励探针输出后写的。本轮只做审阅与交接：**没有启动训练，没有修改源码、权重或运行目录，没有清除 STOP/thermal 标记。**

阅读顺序：先读 [AGENTS.md](AGENTS.md)、本文件、[README.md](README.md)，再核对源码、配置和当前运行目录。`STALE_*` 文件和其他旧报告不是当前状态依据；本文件优先于历史文档中的实现说明。  
特别提醒：[RULES.md](RULES.md) 目前同时保留了新旧规则（例如第 12 行与第 106–112 行），**不能直接把其中的奖励文字当作已批准配置**；规则冲突本身是待清理项。

## 0. 先看结论

1. 主线固定为：**蓝牌（Blue Deck）、金注（Stake 8）、全解锁、玩家可见信息、`POLICY_ONLY_ABI=1` 严格合法掩码自对弈**。
2. 最近一次小丑牌训练目录是 `work/Forkei-BalatroAI/engine-py/runs/bg-local-1221-aids`。它因 **CPU 温度 `95.05°C` 触发安全停机**，状态为 `failed`，不是正常完成，也不是正常到期。当前没有继续训练。
3. **跳盲红线 bug 仍未修**：`SkipBlind` 在动作空间中合法，且没有额外惩罚；但当前奖励让“跳过盲注”损失后续可按期获得的进展奖励，属于结构性打压合法动作。当前 `.05 + .05` 不能直接作为下一代训练基线。
4. **没有确认可直接接入当前主线的公开预训练模型**。`aermjue/balatro-gold-stake-ai` 是黄牌金注、48 个宏动作槽位、30-token 关系特征，不是蓝牌金注严格掩码 ABI，不能直接加载或冒充当前起点。
5. **全动作复刻尚未完成**。特别是原版花色/点数排序、手牌重排语义、观测顺序与策略动作空间的一致性，还没有完成逐项对照；不能宣称已经复刻。
6. 下一会话的最高优先级是：先修奖励与审计，再验严格掩码/全动作和 8-3 结束，再进行任何新训练；不要恢复旧配置。

## 1. 当前进程与运行现场

### 1.1 最近一次训练已经停止

目录：`../work/Forkei-BalatroAI/engine-py/runs/bg-local-1221-aids`

- `supervisor.json`：`state = failed`，原因 `SafetyStop: critical temperature: \_TZ.TZ00 95.05 C, GPU 38 C`，时间 `2026-12-21T01:59:20+08:00`。
- `exit.json`：同一失败状态和原因。
- `STOP`、`STOP.txt`、`thermal.flag`、`thermal_stops.log` 都存在。
- `checkpoints/latest.pt` 存在，大小约 `87,946,801` 字节。
- `progress.csv` 最后一个已完成更新为 update `19`，global step `38,912`。
- `outcomes.csv` 共 `2,687` 行：`won=0`；`final_ante=1` 有 `2,686` 局，`final_ante=2` 有 `1` 局；`max_ante` 也只到 `2`；累计 `skips=2,084`、`clears=36`；`first_skip=1` 有 `1,358` 局，`second_skip=1` 有 `724` 局。

解释：这只能说明**这次配置和这次短训练**学到了强烈的跳盲倾向、几乎不清盲；不能单凭它推断算法上限，也不能把当前权重当成可用主线。

### 1.2 当前机器上还有其他 Python 进程

本次核验时能看到多个 Python 进程，启动时间包括 `18:32` 和 `19:18`。用户此前说明其中包含杀戮尖塔夜间训练。**禁止按进程名、Python 路径或脚本名批量杀死进程**；任何夜间调度必须共享锁并逐个核对。

### 1.3 Git 现场

`BalatroAI` 和 `work/Forkei-BalatroAI` 都有大量既有未提交改动；其中 Forkei 副本的修改是当前实验基础。**禁止 `git reset`、`git clean`、覆盖未提交文件或删除运行现场。** 如需提交，先在明确范围内复核 diff。

## 2. 当前目标配置与最近运行配置

来源：`../work/Forkei-BalatroAI/engine-py/runs/bg-local-1221-aids/config.json` 与 `plan.json`。

- 牌组/难度：`deck=blue`、`stake=8`、`unlock_mode=full`、`endless=false`。
- ABI/观测：`policy_only_abi=1`、`obs_version=5`。
- 网络：`d_model=256`、`n_layers=4`、`n_heads=8`、`d_ff=1024`、`d_trunk=1024`。
- 公开辅助与动作选项：`public_aids=true`、`ordered_targets=true`、`auto_order=false`、`auto_card_order=false`、`move_budget=8`、`hand_move_budget=8`、`preview=true`、`draw_lookahead=false`。
- 当前奖励字段：
  - `live_progress=0.05`
  - `reward_position_clear=0.05`
  - `reward_win_bonus=1.0`
  - `reward_loss_fixed=-1.0`
  - `score_coef=0`
  - `money_coef=0`
  - `deck_quality_coef=0`
  - `step_penalty=0`
  - `reward_margin_coef=0`
- 这次运行是 `adaptive=true`、`full_speed=false`，不是全速无温控模式。

以上配置说明：**当前运行并非“每手之外的纯终局奖励”**；它开启了逐手进展奖励和清盲位置奖励。

## 3. 红线问题：奖励仍在结构性打压跳盲

### 3.1 合法跳盲没有被掩码删掉

证据：

- `../work/Forkei-BalatroAI/engine-py/src/core.rs:1889`：非 Boss 时 `A_SKIP_BLIND` 合法。
- `core.rs:2191-2194`：`Action::SkipBlind` 正常调用 `g.skip_blind()`。
- `core.rs:2532-2534`：合法动作枚举包含 `SkipBlind`。
- `../work/Forkei-BalatroAI/engine/src/game.rs:3444-3449`：`skip_blind_core()` 允许小盲/大盲，Boss 不能跳过。
- `../work/Forkei-BalatroAI/engine-py/src/lib.rs:406-410`：`mask_unmodeled_skips=true` 会直接报错。
- `../work/Forkei-BalatroAI/engine-py/python/policy.py:333-341`：训练配置审计也拒绝该开关非 `false`。

因此问题不在“动作被禁用”，而在**奖励函数让合法动作在数值上吃亏**。

### 3.2 当前奖励代码

证据：`../work/Forkei-BalatroAI/engine-py/src/core.rs`

- `core.rs:2369-2384`：`live_progress` 在 `State::SelectingHand` 每次出牌后，按 `after - before` 的盲注分数进度发奖。这是用户明确反对的“每次出牌/每手分数进展奖励”。
- `core.rs:2385-2405`：进入 `RoundEval` 清盲时发 `reward_position_clear`；`position_paid` 只在实际清盲时更新。
- `core.rs:2418-2429`：仍有旧的 `score_coef`（原始得分）和 `margin_coef`（超杀倍率）代码；当前虽为 0，审计没有禁止重新启用。
- `core.rs:2431-2445`：仍有金额、步数、牌库质量的 shaping 代码；当前虽为 0，仍需按红线审计。
- `core.rs:2446-2464`：到达目标且 `!endless` 时发 `win_bonus` 并设置 `terminated=true`。
- `core.rs:2466-2480`：失败时发 `loss_fixed`，或走旧的比例补偿路径。

### 3.3 探针实测

探针源码：`../work/Forkei-BalatroAI/engine-py/tests/reward_audit_probe_1221.rs`。  
已重新运行 `reward_audit_probe_1221-ef22bdd89e074926.exe --nocapture`，测试通过。

| 配置/场景 | 总奖励 |
|---|---:|
| 当前 `.05 live + .05 position`，1-1/1-2/1-3 全清 | `0.30` |
| 同上，跳 1-1 后清 1-2、1-3 | `0.20` |
| 同上，连跳 1-1、1-2 后清 Boss | `0.10` |
| 当前配置中 `SkipBlind` 动作本身奖励 | `0.00` |
| 仅 `position_clear=.05`，全清 | `0.15` |
| 仅 `position_clear=.05`，跳 1-1 或连跳后清 Boss | `0.15` |
| 仅 `live_progress=.05`，全清 | `0.15` |
| 仅 `live_progress=.05`，连跳后清 Boss | `0.05` |
| 旧 `score_coef=.05`，1-1/1-2/1-3 清盲 | 约 `0.425599 / 0.448870 / 0.460846`，合计 `1.335315` |

结论：

- 跳盲动作当下不扣分，但因为它没有清盲事件，`live_progress` 和 `position_clear` 都不会按跳过位置发放，最终让模型在回报上偏好清盲而不是按局面决定跳盲。这是**结构性歧视**，不是合法动作被删除。
- 仅保留旧 `position_clear` 会把跳过的位置在之后的清盲时补齐，存在“跳盲后赌 Boss/清盲补发”的另一种扭曲风险；也不能未经审计就采用。
- 旧 `score_coef` 是明确的原始分数奖励，已经超出用户红线。

### 3.4 用户已明确的奖励边界与尚待决定的方案

已确定的红线：

- 不按每手/每次出牌后的分数增量奖励；不按超杀倍率直接奖励；不把每手最高分当作唯一最优。
- 不用奖励或掩码打压合法 `SkipBlind`、合法离店、合法打牌。
- 不开启金额、牌库质量、步数等未单独批准 shaping。
- 通关和失败的终端奖励必须经过审计；`endless=false` 时必须能停在通关点。

用户提出但**尚未定稿、未实现**的方案包括：

- 按实际清盲的阶段性进度给小额奖励（曾提议每个阶段 `0.02`，到 5-1/击败 4-3 累计 `0.2`）。
- 通关 `+1`、失败 `-1`，并讨论失败时按实际达成比例给“达成分数”补偿；这个补偿被用户明确理解为**失败/阶段性反馈**，不是每手分数奖励。
- 1-1、1-2、1-3 的奖励延迟到 2-1 统一结算；以及是否只由 8-3 通关结算。
- 跳盲本身怎样在公平、不鼓励“跳过等 Boss”的前提下反映进度。

这些需要在下一会话中结合搜索和实验确定，不能把其中任何一项写成已批准配置。修复跳盲红线时，**不能靠重新开启 `mask_unmodeled_skips` 掩盖奖励问题**。

## 4. 8-3 通关与禁止进入 9-1 的代码路径

代码级核验：

- `../work/Forkei-BalatroAI/engine/src/game.rs:1023`：`win_ante = 8`。
- `game.rs:3125-3129`：Boss 后底注递增，`ante > win_ante` 时设置 `won = true`。
- `core.rs:2446-2464`：目标通关时发 `win_bonus`；`!endless` 时立即 `terminated = true`。
- `game.rs:3444-3449`：Boss 不能跳过。

状态：**代码路径符合 8-3 后结束的设计**；但本轮没有做一场完整从 1-1 到 8-3 后停止的实战回放，因此不能把“不会进入 9-1”写成已完成端到端验收。新会话应补一个可复现的完整通关回放测试，检查 8-3 结算后的状态、终止、奖励和是否出现 9-1 动作。

## 5. 训练入口和审计缺口

### 5.1 `--public-aids` 与奖励被强绑定

`BalatroAI/train.py:31-36`：

```python
env.update(public_aids=True, draw_lookahead=lookahead, live_progress=.05,
           reward_position_clear=.05)
```

问题：

- 开启公开辅助特征会隐式开启 `.05` 逐手进展奖励和 `.05` 清盲位置奖励。
- 特征开关和奖励策略没有解耦。
- 不能直接通过 `train.py --public-aids` 重启训练。

### 5.2 `policy_audit.py` 没有审计奖励

`BalatroAI/policy_audit.py:47-73` 检查自动排序、`mask_unmodeled_skips`、tactician、指定牌型奖励、动作预算、`ordered_targets` 等，但没有检查：

`live_progress`、`reward_position_clear`、`score_coef`、`money_coef`、`deck_quality_coef`、`reward_margin_coef`、`reward_win_bonus`、`reward_loss_fixed` 等奖励字段。

因此运行目录的 `audit_forced_play.json` 中 `pass=true` 只说明**没有发现动作强制项**，不能证明奖励合规。

### 5.3 文档冲突

- `BalatroAI/RULES.md:12` 仍写着 `live_progress=0.05` 和 `reward_position_clear=0.05`。
- `RULES.md:106-112` 又保留“只为实际清盲补位置、每格 0.1”的旧版本说明。
- 新交接和源码行为表明这两套文字不能同时作为现行规范。

下一步必须先让 `policy_audit.py` 能拒绝红线奖励，再更新 `train.py` 与 `RULES.md`；否则训练入口会再次把非法配置注入。

## 6. 全动作复刻、重排和掩码现状

### 6.1 当前动作类型

`../work/Forkei-BalatroAI/engine-py/src/core.rs:373-407` 定义了 19 类动作：

`SelectBlind`、`SkipBlind`、`Play`、`Discard`、`SellJoker`、`SellConsumable`、`UseConsumable`、`MoveJoker`、`Buy`、`BuyAndUse`、`Reroll`、`OpenPack`、`PickPackCard`、`SkipPack`、`CashOut`、`EndShop`、`RerollBoss`、`Reach`、`RearrangeHand`。

其中：

- `SkipBlind` 合法且保留。
- `Reach`（`core.rs:400-404`）是窗口空间的临时映射/可达性动作，不等价于真实牌序改变。
- `RearrangeHand`（`core.rs:405-406`）交换两张真实手牌，需要消耗手牌移动预算。

### 6.2 原版花色和点数重排尚未核验完成

- `../work/Forkei-BalatroAI/engine/src/deck.rs:220-225` 有 `sort_hand_desc`，注释说明这是抽牌后的自动降序排序。
- `../work/Forkei-BalatroAI/engine/src/game.rs` 在 `1433`、`1665`、`2049`、`3409`、`4988` 行调用 `sort_hand_desc`。
- 当前没有发现“按花色排序/按点数排序”作为独立策略动作的直接命名。
- 但原版中花色/点数排序是 UI 重排还是自动规则、它与 `RearrangeHand`/`Reach`、观测顺序、公开概率信息是否等价，**尚未完成逐项对照**。

因此：

- 不能声称“原版排序已经完整复刻”。
- 下一会话需要把原版的每个排序按钮/行为、手牌顺序、目标顺序、窗口映射、公开概率输入逐一对照，并写可复现回归；再决定是否需要新增动作或只提供观测整理。
- 所有重排必须保留公开信息边界，不能把暗牌身份、未来牌序或外部模型答案放入输入。

### 6.3 阶段拆分（战斗/开包/经济）

当前代码按游戏状态机分开动作合法性，阶段拆分本身不等同于禁止合法动作；`SkipBlind` 的问题来自奖励，不是阶段拆分。  
但阶段拆分是否影响采样、GAE 跨阶段传递、价值头和训练效率，尚未做独立对照；不能把“没有影响”当作已验证事实。保留拆分前，应先做阶段统计与消融对照。

## 7. 外部公开模型结论（已撤回旧的乐观结论）

### 7.1 `aermjue/balatro-gold-stake-ai`

本地验证目录：`../work/balatro-gold-stake-ai-review/`（不要清理）。

已核验事实：

- `README_EN.md:7`：评估环境是 `Yellow Deck Gold Stake (b_yellow, Stake 8)`。
- `README_EN.md:25`：输出是 `48-slot legal-masked Dueling Qθ` 等。
- `README_EN.md:26-29`：包含蒙特卡洛战斗模拟、四模型异构集成和概率树搜索。
- 该模型的输入是 30-token 关系特征，动作是 48 个宏动作槽位；与当前蓝牌金注 + `POLICY_ONLY_ABI=1` + 类型/指针严格掩码动作空间不相同。

结论：

- **不能直接载入当前 `BalatroPolicy`，也不能直接把它的权重当作当前主线的 warm-start。**
- 它在黄牌金注上的自报成绩不能当作本环境蓝牌金注成绩。
- 可以研究其架构、课程/搜索和公开评估方法，但任何接入都需要独立适配器、许可核对、公开信息审计和严格掩码验证；不能绕过当前动作边界。

### 7.2 公开模型搜索记录

`BalatroAI/MODEL_HUNT_2026-12-21.md` 存在多处过期/误导内容：

- 第 13 行称当前主线默认 `d_model=192`，但当前 `config.json` 实际是 `d_model=256`、`d_ff=1024`。
- 第 36、38、101 行把 `aermjue` 描述为最接近/优先候选，但它仍是黄牌、48 宏动作槽位、关系特征；不满足当前蓝牌严格掩码主线。
- 第 109 行提出先做独立基线复现；这只能作为研究任务，不能在完成 ABI 与公开信息审计前变成主线起点。

当前可靠结论是：**没有已确认可直接接入蓝牌金注严格掩码主线的公开预训练模型。** 后续若要寻找起点，必须逐项验证蓝牌/金注、合法掩码语义、许可、观测/动作 ABI、隐藏信息边界五项；不再重复泛泛的“有公开权重所以可以接”的结论。

## 8. 下一代模式辅助脚本与夜间调度现状

- `BalatroAI/nextgen_modes.py`：已有信息模式和信息前搜模式的 dry-run manifest/校验，明确不启动训练；当前 `train.py` 只实现信息模式开关，前搜字段是给下一代训练器的契约，标记为不可运行。
- `BalatroAI/mode_report.py`：只读报告，明确分开直接策略结果、信息辅助使用、训练分支反馈、显式前搜；不会把分支反馈日志冒充评估时前搜，也不会把 `draw_lookahead` 冒充前搜。
- 对应测试文件 `BalatroAI/test_nextgen_modes.py` 存在；修改训练/审计后应重新运行。

温控/夜训方面：

- 这次运行由温度安全阈值主动停掉，说明监管链至少在当前路径上能触发 `SafetyStop`。
- 但 `10 小时自迭代 + 定时验收 + 与杀戮尖塔 AI 兼容` 的完整任务尚未验收完成；当前运行不是全速，安全停机后也没有自动续训。
- 下一会话在启动任何长任务前，必须重新核对共享锁、现有杀戮尖塔任务、CPU/GPU 温度、STOP 标记、截止时间、checkpoint 和日志；不得误杀、不得清除既有停止记录。是否继续 10 小时授权，按用户当前最新指示确认。

## 9. 任务逐项核销

| 任务 | 当前状态 | 证据/说明 |
|---|---|---|
| 停止当前不合格环境上的小丑牌训练 | 已完成（由温度安全停机） | `exit.json/supervisor.json` 为 `failed`；没有继续训练 |
| 审阅最近训练问题 | 已完成本轮审阅 | 本文件、运行目录统计、奖励探针输出 |
| 移除跳盲结构性惩罚 | **未完成，最高优先级** | `core.rs:2369-2405` 仍会因跳过清盲而少拿进度奖励 |
| 清理奖励系统并定稿阶段/终端奖励 | 未完成 | 当前 `.05+.05` 明确不可直接重启；方案尚未定稿 |
| 解耦 `train.py --public-aids` 与奖励 | 未完成 | `train.py:31-36` 强绑定 |
| 让审计检查奖励字段 | 未完成 | `policy_audit.py:47-73` 无奖励字段检查 |
| 8-3 通关后停止、禁止 9-1 | 代码路径已核验；完整回放未验 | `game.rs:1023,3125-3129`；`core.rs:2446-2464` |
| 全动作复刻（含原版排序/目标顺序/重排） | 未完成 | 动作枚举已有，但原版花色/点数排序与观测语义未逐项对照 |
| 严格掩码与原版一致性审查 | 部分完成 | `POLICY_ONLY_ABI=1`、`mask_unmodeled_skips` 禁止；完整动作/信息边界仍需审计 |
| 评估阶段拆分（战斗/开包/经济）的影响 | 未完成 | 阶段拆分存在，但没有因果消融结论 |
| 准备前搜模式与信息模式辅助脚本 | 已有脚本与测试，未完成实跑验收 | `nextgen_modes.py`、`mode_report.py`、`test_nextgen_modes.py` |
| 公开预训练起点调研 | 搜索已有，当前无可用直接起点 | `aermjue` 为黄牌宏动作，`MODEL_HUNT` 结论已标记为需复核 |
| 10 小时自迭代/定时验收/与尖塔兼容 | 未完成，当前停止 | 温度安全停机；需要重新做安全和调度验收 |
| 按重要性修改且不遗漏 | 阻塞于以上红线修复 | 不许在未修奖励/审计前重启训练 |

## 10. 禁止事项

1. 不得修改 `POLICY_ONLY_ABI=1` 或绕过严格合法掩码。
2. 不得恢复外部教师标签、手写动作答案、隐藏信息输入、真实种子/未来牌序。
3. 不得恢复每手/每次出牌的分数奖励、超杀奖励、金额/牌库质量/步数 shaping，除非先有明确批准和审计。
4. 不得用 `mask_unmodeled_skips`、奖励惩罚或强制动作压制合法跳盲。
5. 不得把 `aermjue` 权重直接加载进当前主线，也不得把它的动作标签喂给当前模型。
6. 不得删除 `STOP`、`STOP.txt`、`thermal.flag`、`thermal_stops.log`、`checkpoints`、日志或 `work/balatro-gold-stake-ai-review`。
7. 不得按 `python.exe` 名称批量杀掉可能属于杀戮尖塔的进程。
8. 不得在没有完成奖励审计、严格掩码回归、8-3 终止回放验收前直接启动新训练。
9. 不得把 `MODEL_HUNT_2026-12-21.md` 的旧优先结论当成现行授权。

## 11. 下一会话推荐顺序

1. 读 `AGENTS.md`、本文件、`README.md`；核对当前 `config.json`、`exit.json`、停止标记和进程，不要先启动训练。
2. 先修 `policy_audit.py` 的奖励检查，并给 `train.py` 解耦公开辅助与奖励；写一个“开启 public_aids 不自动开启逐手/位置奖励”的回归。
3. 在当前封存的 `bg-local-1221-aids` 之外，用新目录重跑奖励探针，验证跳盲不因奖励结构被默认压制；同时避免制造“跳过等 Boss”反向套利。
4. 完成阶段/终端奖励方案：明确清盲进度、失败补偿、通关 `+1`、失败 `-1`、跳盲如何处理、是否延迟结算、8-3 是否立即终止；所有变更先通过测试，不直接恢复 `.05+.05`。
5. 做全动作/原版排序与观测顺序对照，尤其核对花色/点数重排、`RearrangeHand`/`Reach`、目标顺序、手牌窗口和公开概率信息。
6. 运行严格掩码、动作合法性、知识/内容回归和 8-3 完整通关回放；确认 `POLICY_ONLY_ABI=1`、无空掩码回退、无 9-1 动作。
7. 这些验收通过后，再按用户最新授权选择是否启动短时/自迭代训练，并先做温度、共享锁、杀戮尖塔任务和截止时间检查。

## 12. 本地复核命令（只读）

```powershell
$run = 'C:\Users\MI\Documents\ChatGPT\小丑牌\work\Forkei-BalatroAI\engine-py\runs\bg-local-1221-aids'
Get-Content -LiteralPath (Join-Path $run 'exit.json') -Raw
Get-Content -LiteralPath (Join-Path $run 'config.json') -Raw
Import-Csv -LiteralPath (Join-Path $run 'outcomes.csv') |
  Group-Object final_ante |
  Select-Object Name,Count
```

奖励探针可执行文件（若二进制仍存在；不需要训练）：

```powershell
$exe = Get-ChildItem -LiteralPath 'C:\Users\MI\Documents\ChatGPT\小丑牌\work\Forkei-BalatroAI\engine-py\target\debug\build' -Recurse -File -Filter 'reward_audit_probe_1221-*.exe' |
  Select-Object -First 1 -ExpandProperty FullName
& $exe --nocapture
```

## 13. 归档记录

旧现行交接已按项目规则重命名保留：

- 旧文件：`BalatroAI/HANDOVER.md`（2026-12-20 20:14 标题）
- 归档：`BalatroAI/STALE_HANDOVER_2026-12-20.md`
- 归档前 SHA-256：`4B5DB76159F70EFFB9F9079FD3AFB6FE8C49550499A09D049149B70A7B8102CE`

按要求只改名、不删除旧文件；`STALE_*` 正文禁止作为当前依据。
