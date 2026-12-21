# 规则覆盖和模型能看到的信息

## 当前奖励契约（2026-12-21 起，终局奖励）

蓝牌金注（Blue Deck / Stake 8）严格掩码主线的奖励以 `voucher_train.py` 的 `ENV` 和 `policy_audit.py` 的 `reward_contract_problems(..., require_complete=True)` 为准。16 个字段必须完整传入，缺任何一个都拒绝启动，避免回落到 Rust `RewardConfig::default()`。

- 12 个 shaping / 进度系数恒为 0：`live_progress`、`reward_position_clear`、`reward_blind_base`、`reward_ante_clear`、`reward_boss_extra`、`score_coef`、`money_coef`、`deck_quality_coef`、`step_penalty`、`reward_margin_coef`、`reward_post_goal_ante`、`reward_loss_frac_scale`。
- `reward_blind_scale_with_ante=false`。
- 通关 `reward_win_bonus=+1.0`，失败 `reward_loss_fixed=-1.0`，`reward_margin_decades=1.0`。
- 非终局转移奖励为 0：清盲、跳盲、进度、分数、金额、牌型、牌库质量都不给分。跳盲仍由模型自主决定，只通过之后的对局结果影响回报，不再被奖励结构直接压制；也不追补“跳过等 Boss”的反向套利。
- 审计入口：`policy_audit.py` 的运行目录 / `--env-json` / `--command` 审计都要求完整契约；`night_train.py` 在 `resolve_env_args` 之后调用 `audit_config(vars(args))` 拒绝非中性 P1 与旧奖励配置；`policy.py` 的 `require_neutral_options` 对嵌套 `env_json` 强制完整契约，旧的宽松最小 checkpoint 仍可被读取，但不能作为新基线。
- 回归：`BalatroAI/test_order_guard.py`、`work/Forkei-BalatroAI/engine-py/python/tests/test_policy_control.py`、Rust `engine-py/tests/goal.rs::blue_gold_terminal_only_reward_contract_and_reset`。

下文 2026-12-20 章节里的 `live_progress=0.05`、清盲再给 `0.05`、回溯每格 `0.1` 都是**历史配置，已禁用**，不得复制到新训练。

## 历史：2026-12-20 晚间公开辅助实验（已归档）

以下以 `bg-local-1220-aids3h` 为准，属于历史实验记录。下文旧进度奖励、未接入补抽和描述表关闭等说法只适用于该历史实验；奖励口径以本节开头的“当前奖励契约”为准。

- 开关 `--public-aids` 使用独立构建 `cargo build --lib --features extension-module,public-aids --release --offline --locked -j 1`。在 v5、启用公开预览时使用。扩展 `sub_play` 宽 32、`g_pv` 宽 162，网络读取扩展后的弃牌和全局特征。旧构建宽 12 和 24，权重不可混用。评测加载器恢复公开辅助开关，不恢复训练奖励。
- `g_pv[52:162]` 按弃 1–5 张分别列出 13 点数、4 花色、蓝蜡、黄金增强、两者并集、钢铁、红蜡的至少一次命中率。公开无序牌库无放回计算，使用实际手牌空间、牌库数量与蛇的补抽规则。手牌或小丑顺序隐藏、有未明弃牌、手牌超过 10 张或窗口映射非恒等时停用新增辅助。挑战局不算补抽，补抽超过 10 张不算该项。
- `sub_play[:,12:32]` 依次为有效位、补抽量除以 5、上述五种属性命中率、单次对子/三条/四条/同花、相应多次概率、前搜轮数除以 3、留手蓝蜡和黄金数量各除以 10、单次和多次顺子概率。每种成型数值取各固定目标中概率最高的一项。算的是含有目标结构的概率，不保证最终计分牌型或过盲。点数和花色按牌面，剔除石头牌，不推断百搭、特殊小丑、盲注减益等效果。
- 多次弃牌以 `--draw-lookahead` 另开，默认关闭。满手、无强制牌、非蛇，最多连续 3 次且不超过剩余次数。按保留目标命中、重抽未命中槽位的固定假设递推，顺子去重，忽略中途新增限制或牌库变化。只算条件概率，不执行假设中的动作。
- 明牌战斗局面独立搜索两类即时摆位。手牌比较可选子集的最优出牌和留手顺序，小丑采用引擎交替搜索，单个出牌组合的穷举阈值为 120，超过时局部搜索。不承诺联合全局最优。手牌和小丑结果分别占 `g_pv[24:38]` 和 `[38:52]`，含有效位、估分、移动开销、搜索工作量和候选排列。超过移动预算不提供该方案，小丑超过 10 张或有固定槽位时关闭小丑搜索。所有移动仍由模型提交，禁止自动换位。
- **（历史，已禁用）** 该轮 `live_progress=0.05`，首次推进的盲注按实得分数占目标的增量最多给 0.05，实际清盲再给 0.05。跳盲当下为零，下一盲不再追补跳过的位置，回溯重过历史已付位置不给分。失败 −1，通关另加 1，利息、购物、指定牌型、跳盲均无单独奖惩。该配置让跳盲直接损失后续进度奖励，已被纯终局契约取代。
- 保留分阶段估值、同策略单步配对反馈 0.1。跨阶段回传开启，折扣与各阶段 GAE 系数均为 1，32 步片段内跨战斗、经济、开包传递真实收益。终局切断，未结束片段末端仍依赖价值估计。学习率 0.00015，预热 32,768 步。多项同时改变，只作整体验证。
- 每次完成更新输出 `outcomes.csv`，按完整训练局统计，结合 `progress.csv` 的步数核对。首底注小盲和大盲是否跳过分别看 first_skip 和 second_skip，last_blind 为最后观测到的盲注，shops 为进店次数，含关包回店。draw_rows 是有效弃牌候选累计数，hand_searches 和 joker_searches 是有可用结果的决策次数。都不代表已掌握或独立通关率。

## 当前边界

搭乘巴士按它结算时的计分牌判定。石头 J、Q、K 在吸血鬼去除增强前后，判定可能不同。迈达斯面具和吸血鬼也按小丑顺序执行。实测条件及概率辅助边界见[实战技巧清单](SKILLS_2026-12-20.md)。策略可自主探索这些行为，禁止把测试指定顺序、出牌、目标、估分排名或概率阈值变成训练答案、额外奖励或合法性限制。

本地 Forkei v5 将动作 16 用于交换两张不同的手牌。战斗选牌阶段，以及已发手牌的塔罗包、幻灵包内，至少两张、预算尚余且引擎允许拖动时才开放。卡包内容不能拖动。跨窗口调整只用于战斗。手牌、小丑、跨窗口的移动上限分别为 8、8、5，交替移动不刷新预算。原版必选标记随实体牌移动。死神的有序目标动作将第一次点击作为目标、第二次作为来源，若来源在左且允许拖动，先交换两张牌再按实际左右结算。详见[掩码回归](MASK_CHECK_2026-12-20.md)。

活跃局面没有合法动作时显式报错。正常终局和达到总步数上限的局面可以返回空掩码。整批执行前拒绝非法动作；执行中才出现的空掩码会终止该批，不计为回退、普通截断或已完成对局。此时其他路可能已经推进，不能重试该批或假定已回滚。

训练已切回本地 v5。射月、哑剧、致胜之拳、钢铁与红印的多牌测试见[留手次序](HELD_ORDER_2026-12-20.md)。当前牌序的公开分数进入网络。禁止用摆位探针替策略移动，或把诊断的较高分布局当成训练标签。

遵守[自主决策约束](AGENTS.md)。只有原游戏合法性可以规定必须选哪张牌。按用户对 Walter 独立实验的限定，商店界面与店内星球、标准、小丑和幻灵包禁用相邻换位 15–18。模拟器没有货架或卡包内容排序动作，所限对象为持有小丑和手牌。保留塔罗包、跳盲赠包和对局内的手动重排。死神以手中实际左右位置决定复制方向。删除人为指定策略、强制排序、特殊回退与旧检查点豁免。分数、牌型描述和公开概率只能作为输入。直接预测、逐候选即时报分和运行时分支分别计量，参见[分档与配对结果](POLICY_ONLY_2026-12-20.md)。

[独立训练说明](WALTER_NIGHT_2026-12-20.md)记录了即时报分、按完整卡牌变体计算弃牌补抽分布和单步重采样反馈。三者均不直接指定下一步。

[原版逐项清单](KNOWLEDGE.md)保留各层证据。下文的主模型和夜训结果均为历史权重的离线报告，不能用来推断新模型掌握程度。旧权重禁止恢复。

## 2026-12-19 晚间核验

**尚未掌握全部规则。** [冻结权重诊断](knowledge_probe.py)分别读取主检查点和夜训推理权重。两者都没有启用规则分支或描述表。物品 ID、状态、合法动作和即时报分仍可进入策略。每个项目只构造一个固定局面，标签是合成替换。下列数字只统计遮挡字段后绝对变化超过 0.0001 的次数。

| 遮挡的字段 | 主模型 | 夜训 | 观察量 |
|---|---:|---:|---|
| 持有塔罗 ID | 22/22 | 20/22 | 原动作对数概率 |
| 已兑换券的持有位 | 32/32 | 32/32 | 跳过与选盲的对数概率比 |
| Boss ID | 28/28 | 28/28 | 同上 |
| 小盲标签与轨道目标 | 24/24 | 24/24 | 同上 |
| 现金 | 11/12 | 11/12 | 同上，含现金本来就是零的一行 |

上述五组遮挡都没有改变贪心首选。固定首盲测试中两份权重始终选盲。塔罗六个通用效果字段只能区分 5 组，战车、死神、正义等共享一组。即使启用现有静态表，22 张塔罗也只有 21 种描述，女祭司和皇帝相同，24 个标签只有 21 种描述。单独的 ID 仍能区分这些牌。主线给出预览，不把最高分直接写为策略答案。小丑和哑剧专项见[已有实测](SELF_TRAINING_2026-12-19.md)。

**实际券价与现金。** [公开商店诊断](shop_knowledge.py)使用归档的 404 行公开输入，主券价格在 `shop[:,6,6]`，主券身份有货位和全局两份。99 行同时允许买主券和直接离店，涵盖 17 种券，97 行价格 10、2 行价格 7。主模型有 41 行、夜训有 25 行买主券的联合概率高于离店。分别遮掉价格、两处 ID、现金后，两动作的排序翻转次数为主模型 3、17、0，夜训 8、6、0。现金仍改变了 99、98 行的对数概率比。合法掩码、信用和利息档等线索保留，置零是人工干预，不能把该实验解释为真实降价效果或买券率。

**愚者可复制的牌。** 先用隐者再用节制，或反过来，现金都为 8，持有愚者。两条历史在旧 v5 的四块输入逐字节相同，复制结果却分别是节制和隐者。新版环境可选 `observe_last_tarot_planet=true`，在原有 `g_r5[51:63]` 编码公开使用过的最近一张塔罗或星球。2 位类别、4 位组、6 位组内位置可以区分全部 34 张，未使用或新局全零。默认关闭，训练和看门狗用 `--observe-last-tarot-planet` 显式开启，恢复同目录时核对，评估读取配置并允许显式关闭。掩码、奖励、复制结果及网络宽度保持不变。两份旧权重在这对局面仍分别都用愚者、都卖愚者。学会利用需要另测。

数据保存在本地 `output/knowledge-1219/report.json` 和 `shop.json`。下方为前期记录。

## 前期观测布局

本页对应隔夜模型。之后的新增输入对照组（历史资料）另接入金注后续分数表、标签与券的效果及当前购买力。两者的输入版本应分开比较。

**2026-12-18 · 蓝牌金注，主模型 11,173,888 步。** 现有证据不能证明模型掌握全部规则。模拟器负责发牌、判断动作是否合法和结算。网络根据可见状态、候选动作和训练回报学习偏好。它可以认出一张券，却可能不知道为什么值得买，也可能因后续能力不足而低估某条路线。

本页核对的是 [Forkei 模拟器的固定版本](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/README.md)、[本项目补丁](patches/blue-gold.patch) 和 本轮检查点（历史资料）。范围是 Balatro 1.0.1o 的模拟环境，未做本机原版逐动作全量复验。下表中的效果按本版代码记录。

## 从游戏状态到策略

| 规则 | 环境与网络之间的接口 | 尚不能推断的能力 |
|---|---|---|
| 盲注目标与节奏 | 本轮开着预览。`g_pv[7:10]` 给小盲、大盲、Boss 所需分数，按 `log2(1+分数)/16` 压缩。还给剩余分、每手需要的分数、可直接过盲的出牌等 | 知道 2-1 的门槛，不代表会在上家商店提前补足缺口 |
| Boss | Boss 和当前盲注 ID，是否生效、被禁用、已触发、受影响花色、人头牌、牌数和牌型限制等。v5 在 Boss 后商店也给下一底注公开的 Boss 与目标 | 尚未逐个 Boss 检测能否为限制而留牌、换牌或改造构筑 |
| 出牌与弃牌 | 手牌、牌型等级、剩余牌组成、可选组合、合法掩码和即时算分辅助。顺序由策略手动调整。10 张选择窗口可通过 `reach` 调入窗口外的牌 | 即时最高分能否换来最佳整轮组合、何时弃牌、如何对付暗牌都要另测 |
| 小丑、消耗牌与卡包 | 物品 ID、可见的状态与计数、版本、贴纸、槽位、价格、合法对象。效果由模拟器执行 | 组合收益、卖出顺序、延迟触发以及金注的租用和易腐代价 |
| 商店与利息 | 钱、价格、持有物和可执行操作。正常蓝牌每满 5 元计 1 元利息，初始按最多 25 元计 | 存到 25 是收益上限附近的一种选择。若 2-1 要 1,000 分，保命支出可能更优 |
| 优惠券 | `global[129:161]` 标出本局已兑 32 券。商店和开包状态有主券 ID，店内货位也有物品 ID。`g_r5` 另有 16 个上位券档案解锁位、重抽 Boss 状态等 | 本轮全解锁使解锁位基本固定。输入没有直接给出每对券的前置关系、下张到店概率、应付价格上限 |
| 跳盲标签 | `global[161:185]` 为持有数量，`[185:209]`、`[209:233]` 分别为小盲和大盲的标签独热编码。v5 补充轨道标签的目标牌型、5 项发现状态及盲注状态 | 看得出不同标签，仍要学习兑现时机、机会成本及一次跳盲后再跳的风险 |
| 进度与回溯 | 当前底注、盲注位置、已持券等可见。最高已付位置 `position_paid` 保存在环境，未作为专门特征送进策略 | 回溯后能否分清相同位置的不同历史，尚无充分证据 |

字段以 Python 左闭右开区间表示。可核对[观测布局](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine-py/src/spec.rs)、[分数要求](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine-py/src/obs_v4.rs#L478-L496)、[券和标签状态](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine-py/src/core.rs)、[v5 补充字段](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine-py/src/obs_r5.rs#L42-L78)和[策略编码器](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine-py/python/policy.py)。本轮模型仅见蓝牌、金注、全解锁这一种训练配置。上游列出的 150 张小丑、15 套牌、8 种赌注、20 个挑战是引擎范围。v5 观测仍有限额，分别容纳 32 张手牌、24 张小丑、16 张消耗牌和 8 个额外券位，极端叠加需另测。

### 已有的效果表接入到哪一步

本轮 `descriptors=false`，`type_skip=false`。物品可通过 ID 学习嵌入，状态变化与预览也能间接体现效果。引擎可导出 `desc_voucher()`（33×37，含空行）和 `desc_tag()`（24×35）。[券描述表](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/docs/descriptors/vouchers.csv)含类别、上下位、手数、利息上限等，但有些效果只给粗分类，例如两级重抽券都标记了重抽能力。

[训练代码](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine-py/python/train_v3.py)的 `--descriptors` 读取物品目录和盲注两张表，商店中的券能走物品目录分支。当前策略没有直接查 `desc_tag()` 的路径。开启该开关仍需分别验证标签、已购券和候选券的输入。完整的规则文本没有直接喂给网络。

## 16 组优惠券

[前置配对](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/item_gen.rs#L80-L100)和[入池条件](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/item_gen.rs#L480-L501)区分了档案解锁、本局持有和商店出现。正常抽券时，本局已兑下位券才有资格出现对应上位券。仍受解锁、已购、在店排重等限制。效果来自[兑换处理](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/game.rs#L4617-L4696)、[开包](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/game.rs#L4814-L4852)、[牌面生成](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/item_gen.rs#L989-L1026)、[计分](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/scoring.rs#L1160-L1168)及[重抽 Boss](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/game/tags.rs#L225-L257)。

| 下位券 | 作用 | 上位券 | 作用 |
|---|---|---|---|
| Overstock | 商店普通货位 +1 | Overstock Plus | 再 +1 |
| Clearance Sale | 折扣 25% | Liquidation | 折扣提高至 50% |
| Hone | 版本生成倍率调到 2 | Glow Up | 调到 4 |
| Reroll Surplus | 商店重抽基础费用 −2 | Reroll Glut | 再 −2 |
| Crystal Ball | 消耗牌槽 +1 | Omen Globe | 秘术包可出现幻灵牌 |
| Telescope | 天体包保证包含最常打牌型对应的星球牌 | Observatory | 持有匹配牌型的星球牌，每张使该牌型倍率 ×1.5 |
| Grabber | 每轮出牌次数 +1 | Nacho Tong | 再 +1 |
| Wasteful | 每轮弃牌次数 +1 | Recyclomancy | 再 +1 |
| Tarot Merchant | 商店塔罗生成权重调到 9.6 | Tarot Tycoon | 调到 32 |
| Planet Merchant | 商店星球生成权重调到 9.6 | Planet Tycoon | 调到 32 |
| Seed Money | 计息本金上限升至 50 | Money Tree | 升至 100 |
| Blank | 无即时增益，开启右侧券的入池条件 | Antimatter | 小丑槽 +1 |
| Magic Trick | 商店可售扑克牌 | Illusion | 店售扑克牌有机会带增强或特殊版本 |
| Hieroglyph | 底注 −1，每轮出牌次数 −1 | Petroglyph | 底注再 −1，每轮弃牌次数 −1 |
| Director’s Cut | 每底注可花 10 元重抽 Boss 一次 | Retcon | 每次 10 元，取消次数限制 |
| Paint Brush | 手牌上限 +1 | Palette | 再 +1 |

商店商品的基础生成概率取决于该类权重占所有候选类别总权重的比例。Blank 的价值取决于还能逛多少家店、额外小丑槽的边际收益及当前生存压力。

### 历史：回溯与进度奖励（2026-12-20，已禁用）

以下高水位进度奖励属于 2026-12-20 历史配置，**2026-12-21 起全部关闭**（见开头“当前奖励契约”）；保留仅作对照。该历史轮次每次**实际清盲**才比较位置。小盲、大盲和 Boss 依次记为 1、2、3，位置为 `3 × (底注 − 1) + 盲注序号`。只为超出历史最高已付位置的部分每格给 0.1。跳盲当下为零，下次真的通过才补齐差额。通关另加 1，失败扣 1。购买、持券、存钱、拿标签均无独立奖励。

- 打过 1-1 后买 Hieroglyph，回到第 0 底注。在第 0 底注清盲及重过 1-1 都不加进度分。首次过 1-2 才再加 0.1。
- 打过 2-1 后回到第 1 底注，历史最高位置仍为 4。再过 2-1 无重复分，首次过 2-2 才再加 0.1。
- 回溯依然能多获得商店机会和准备时间。两张券都允许买。实测新模型买了 93 张 Hieroglyph 和 4 张 Petroglyph，258 次未刷新纪录的清盲奖励均为零。不能由此推定每次买券都合理。

## 24 个跳盲标签

名称去掉代码前缀 `tag_`。星号表示[标签表](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/content.rs#L381-L405)里最低底注为 2，另有发现条件。触发见[标签实现](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/game/tags.rs)、[取得与复制](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/game.rs#L3444-L3506)、[杂耍](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/game.rs#L1407-L1411)和[投资与利息结算](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/src/game.rs#L3203-L3218)。

| 标签 | 收益与时点 |
|---|---|
| uncommon、rare | 商店生成免费非常见或稀有小丑，受剩余池限制 |
| foil、holo、polychrome、negative＊ | 给合适的无版本商店小丑加闪箔、全息、多彩或负片，并令其免费 |
| investment | 击败 Boss 结算时 +25。该轮利息按结算前钱包计算 |
| voucher | 下家店多一张可购买的券，仍需付费 |
| boss | 免费重抽当前底注 Boss |
| standard＊、charm、meteor＊、buffoon＊ | 分别免费打开超级标准、超级秘术、超级天体、超级小丑包 |
| ethereal＊ | 免费打开普通幻灵包 |
| handy＊、garbage＊ | 按累计出牌次数、剩余未用弃牌累计数分别给钱，每次 1 元 |
| coupon | 下家店开店时普通货架和卡包免费，不含券和重抽后新货 |
| double | 复制下一个非 Double 标签 |
| juggle | 下一轮手牌上限 +3 |
| d_six | 下家店首次重抽的基础费用归零 |
| top_up＊ | 有空槽时生成至多两张普通小丑 |
| skip | 按累计跳盲数每次 5 元，含本次 |
| orbital＊ | 指定牌型升 3 级 |
| economy | 增加相当于当前非负余额的现金，最多增加 40 元 |

“首底注考虑在 1-1 或 1-2 选一次投资或魅力，通常不连跳”属于待测策略，非游戏限制。免费包没有固定 20 元的现金结算。应与少打一盲、少逛一次店、能否活到投资到账等后果一起比较。

## 怎样复核

rule_audit.py（历史资料） 交叉核对运行中扩展的券和标签目录、Rust 配对、已建模标签清单和表结构，并对两个检查点做控制输入测试。代码覆盖、特定场景下的正确结算、策略会利用规则，分别需要不同证据。此次还跑了以下 6 组 Rust 测试，共 30 项通过，覆盖范围限于测试样本。

```powershell
$py = '..\work\Forkei-BalatroAI\engine-py\.venv\Scripts\python.exe'
& $py -B -X utf8 rule_audit.py
cargo test --locked --manifest-path ..\work\Forkei-BalatroAI\engine\Cargo.toml --test tag_parity --test shop_actions_parity --test boss_parity --test blind_requirements --test descriptors --test descriptor_deviations
```

[标签对照测试](https://github.com/Forkei/BalatroAI/blob/227a83b75a53a277c4aeac2636b6c3f3a01fe823/engine/tests/tag_parity.rs#L1-L13)会重放上游用原版 Lua 生成的固定操作和预期结果，覆盖全部 24 个标签、两级 Boss 重抽与天文台计分。另行在 `engine-py` 运行的 `goal` 和 `obs_v4` 共 46 项也通过，其中包括重复过盲、跳后失败、进度累计及观测测试。没有穷举所有标签、券和小丑组合。

本轮行为测试（历史资料） · 研究来源与后续验证（历史资料）
