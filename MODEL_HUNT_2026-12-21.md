# 【已读 2026-12-21 · 知夏】公开许可 Balatro 模型广搜与起点评估（2026-12-21）

> 状态：本文件是 12-21 白天广搜的索引。起点优先级已被 [EXTERNAL_RESEARCH_2026-12-21.md](EXTERNAL_RESEARCH_2026-12-21.md) 的实时复核取代；冲突处以新文件为准。下面的网络维度、`aermjue`、`Attol8/balatro-sim`、`Attol8/balatro-ai` 四处已按实时证据修正。

## 结论摘要

这次广搜确认：**公开代码许可 + 公开权重**的 Balatro 模型确实存在，而且有少数可以直接作为独立训练/推理起点，或者通过适配器作为新模型族起点。之前把评估范围缩窄成“能否直接替换当前主网络权重”，因此漏掉了这一层；这个判断需要更新。

但必须把三件事分开：

1. **代码许可证**：MIT / Apache-2.0 等是否覆盖仓库；
2. **权重许可证**：作者是否明确把 `.pt` 权重纳入许可，或只给了上游代码许可；
3. **ABI 兼容性**：观测张量宽度、token 布局、动作类型、subset/pointer 头、state_dict key/shape 是否与我们的 `BalatroPolicy` 完全一致。

当前我们的主线是 `POLICY_ONLY_ABI=1`。最近实验运行（`work/Forkei-BalatroAI/engine-py/runs/bg-local-1221-aids/config.json`、`plan.json`）的网络是 `d_model=256, n_layers=4, n_heads=8, d_ff=1024, d_trunk=1024`；而 `work/Forkei-BalatroAI/engine-py/python/policy.py` 的类默认值仍是 `d_model=192, n_layers=4, n_heads=6`。两者不是同一个口径：写实验配置时引用前者，写代码默认值时引用后者。token 为 hand/jokers/consumables/shop/pack/global，动作空间为 19 类动作、637 个 <=5-of-10 子集和多个 pointer head。**截至 12-21 晚没有发现任何外部权重与这个 ABI 完全一致。** 因此：

- **直接 `load_state_dict` 载入我们现有网络：没有验证到可行候选。**
- **采用外部完整环境/网络作为独立起点：有成熟候选。**
- **把外部网络改写/适配到我们的公开观测和合法动作空间：有候选，但属于新模型族接入，不是直接续训。**
- **吸收架构、课程、搜索协议或公开评估方法：可以立即做。**

## 搜索范围与证据

- GitHub 检索 10 组查询，原始结果 624 条，去重后 395 个仓库。
- 按 Balatro / RL / agent / bot / checkpoint / mask / PPO 等关键词筛出 170 个相关候选。
- API 许可证分布：MIT 52 个、Apache-2.0 2 个、NOASSERTION 6 个、GPL/AGPL 12 个、无许可证或未识别 97 个。
- 对其中的 20 个重点仓库抓取了 repo 元数据、releases、tree、README、LICENSE，并抽取网络/观测/动作源码。
- 对 Hugging Face 上的 Balatro 相关模型页抓取了 README/config/文件列表，发现 4 个公开候选（含 AnteZero 复现和 laya）。
- 本地原始证据：`work/model-hunt-1221/`（`q01.json`–`q10.json`、`candidates.json`、`repos/`、`hf/`、`src/`）。
- 另外复核了本地已有的 `work/balatro-gold-stake-ai-review/`，确认 `aermjue/balatro-gold-stake-ai` 仓库自带 4 个权重，并用 PyTorch 实际读取了其中张量和参数量。

## 候选分级

### A1. 原“优先验证”项：降级为牌组不匹配的对照基线

| 候选 | 许可证与权重 | 规模/成绩 | 与本项目的关系 |
|---|---|---|---|
| **aermjue/balatro-gold-stake-ai** | MIT；仓库直接带 4 个权重，约 8–16MB/个 | 4 个 Transformer 集成，约 1.97M/2.77M/3.57M/3.94M 参数；**黄牌（`b_yellow`）金注 Stake 8**：400 盲测 247/400 = 61.75%，100 局真机 66/100；单次前向输出 48 个合法动作槽位的 Dueling Q + 策略先验，另带 Monte Carlo 战斗模拟与概率机会树搜索 | **牌组不同（黄牌不是蓝牌）**，且带搜索；输入 30-token 关系特征、48 个宏动作槽位，和我们的 ABI 不同。只能作跨牌组外部对照，不能作 Blue Gold 主线起点，也不能直接载入 `BalatroPolicy`。 |

补充（降级理由）：`aermjue` 的评测全程是 Yellow Deck Gold Stake，`--deck b_yellow --stake 8`；成绩包含 Monte Carlo 战斗模拟/机会树搜索，不是纯掩码策略成绩。其四个架构 preset 为 `deep128`、`eq160`、`sw192`、`wide224`，其中 `sw192` 的 `d_model=192`、`n_heads=6` 只是局部数值和我们的默认配置相近，token 布局、动作 decoder、state_dict key 都不同，不能误判为可加载。其网络源码、动作空间和权重已在本地 `work/balatro-gold-stake-ai-review/` 验证。

### A2. 成熟度最高的 MIT 公开模型

| 候选 | 许可证与权重 | 规模/成绩 | 与本项目的关系 |
|---|---|---|---|
| **namecallfilter/antezero** | MIT；release `v0.2.0/antezero-v0.2.0.pt` 37.5MB，`v0.1.0` 87.1MB | Entity Transformer；自报无搜索白注约 94%、金注约 12%；15 副牌 × 8 注 122,880 局评估 | 许可证干净、社区最成熟、成绩强；但 README 明确说明 master 的 observation/action layout 与 v0.2.0 bot 不同，版本 ABI 会漂移。必须锁定 commit 并运行其 Rust 环境，不能直接接到我们的网络。 |

适合作为“完整外部栈”起点：若目标是研究高胜率策略、训练配方和掩码/动作分解，可以按作者固定 commit 运行和续训。若要迁到我们环境，需要独立适配器，且不得把重排/暗牌等隐藏信息带进输入。

### A3. 许可证最干净的低胜率公开权重起点

| 候选 | 许可证与权重 | 规模/成绩 | 与本项目的关系 |
|---|---|---|---|
| **wwqcleverghost/balatro-ppo** | HF 页面 `license: mit`；README 明确写明代码、权重、评估数据、日志均 MIT；最终 `final/stage3_final_4921k.pt` 约 4.92M steps | 960k 参数，3 层 Transformer d=128；全动作（出牌/弃牌、盲注、商店、卡包、塔罗/幻灵目标、小丑移动）；Red/White 300 fixed seeds 2.0% 胜率 | 最适合做“从一个完全公开许可的小权重开始”的受控试验：模型小、审计成本低、权重许可明确。但状态是 mod 的 JSON，动作是 697 个离散动作，和我们的 entity-token + 19 类动作 ABI 不同，必须写适配器或直接在它的环境/动作空间训练。 |

### B. 有公开权重，但需要先解决许可证或工程规模问题

| 候选 | 许可证/权重 | 判断 |
|---|---|---|
| **happyPydog/AnteZero-16M**（HF） | `model.pt` 65.8MB、`checkpoint.pt` 133.4MB；16,439,137 参数；固定 8,010 局金注 3,604 胜（44.99%），无搜索贪心；1,310,720,000 env steps，1× RTX PRO 6000 约 17h23m | 结果有吸引力，但 **HF 页面没有单独 `license:` 标签**，只说明上游 AnteZero 软件为 MIT，未另写权重许可。作为内部研究可谨慎评估，正式作为默认起点前应取得作者对权重许可的明确说明；且必须锁定 AnteZero commit `4475dad`，与 v0.2.0 bot 不兼容。 |
| **DYHAI/Joker-Zero** | MIT；多个 release，约 74MB/份，1.06B/1.48B 等级训练 | 许可证明确、权重公开，但 PRNT 系架构、观测/动作完全不同，训练规模远大于本机可承受的常规续训。适合参考训练工程和独立复现，不适合直接本地 warm-start。 |
| **Attol8/balatro-sim** | MIT（README 徽章 + LICENSE）；release `v1.0-paper`（2026-11-27）公开 5 个权重：`ppo-blue-gold.pt` 14.4MB、`ppo-red-gold-v2.pt` 23.7MB、`m9-exit-g1.pt` 34.8MB、两个 Plasma endless 20MB 级，合计约 116MB | 已从“PPO 示例”升级为正式论文仓库：Blue Gold untouched test n=64 greedy 12.50%、risk-gated 2-ply 21.88%；15 牌组白注 generalist 90.8%（1,920 局）；Plasma Endless Ante-8 71.9%→89.1%。ABI 是它自己的 Rust 模拟器 + entity transformer，仍不能直接载入。详见 EXTERNAL_RESEARCH_2026-12-21.md §3.1。 |
| **StevenLi-phoenix/laya-balatro / HF Steven10429/laya-balatro** | HF `license: apache-2.0`；4 个约 399MB 权重；421M ModernBERT-large，文本状态 + 选项打分 | 许可证清晰，但模型巨大、接口是文本/候选动作，随机种子平均只到 Ante 2–3，本地推理和训练成本不划算；仅适合研究文本先验或独立基座。 |
| **TylerFlar/jackdaw-balatro** | MIT；`examples/results/maskable_ppo_balatro.zip` 约 2.5MB | 有公开权重，但只是 SB3 MLP（256,256）示例，输入为 jackdaw env observation，不是结构化 Transformer，也没有可比的强策略成绩。适合借仿真与 PPO 基线。 |

### C. 许可证文件明确，但没有公开可用权重

| 候选 | 许可证 | 可借用内容 |
|---|---|---|
| **oliverhutch2021/AlphaBalatro** | LICENSE 文件开头为 MIT（GitHub API 为 NOASSERTION）；未在 repo tree/releases 找到 `.pt/.safetensors` 权重 | **红牌** Red Deck，每注 10,000 个未动过的 `EXAM_BASE` 种子（合计 80,000 局），greedy 零前瞻：White 94.39%、Gold 16.45%（15.7–17.2）；另有 PolicyV2（Modern Transformer + RMSNorm/QK-Norm/SwiGLU + 语义全局 token + `(kind, slot)` action token pointer）。可借架构、观测和安全训练流程，不能 warm-start。 |
| **Anto640/balatro-engine-sim** | MIT；无神经网络权重 | 模拟/启发式引擎与约 41% 自报成绩，可做环境/规则参考。 |
| **PrimalMentat15/Gambit** | MIT；权重在 gitignore，无 release 权重 | PPO/策略一致性与训练工程参考。 |
| **njiedev/PRNT** | MIT；无可下载权重 | 战斗/商店/选盲时间尺度与 GAE 设计参考。 |
| **Khetnen/balatro-zero** | MIT；无策略权重，另有 CC0 `llm-corpus-v1` 数据 | Gumbel expert iteration、失败分析；自报 full-run 胜率仍接近 0。 |
| **crosage/balatro-ppo** | MIT；无仓库权重 | 实时训练面板和 PPO 代码参考。 |
| **Michael-OvO/balatro-rl** | Apache-2.0；无 release 权重 | maskable-PPO + 双引擎环境参考。 |
| **ROrmand/Balatro-AI-Project** | MIT；有 0.2MB 级小 BC 权重（如 `bc_policy_008.pt`） | 仅可作为小规模 BC 样例，非强策略，且与我们的动作 ABI 不同。 |

### D. 不纳入起点清单

- 无明确许可证或只给代码/工具、没有公开权重的仓库；
- 只有启发式/LLM 工具链、没有 Balatro 决策策略权重的仓库（如 `Attol8/balatro-ai`：AGPL-3.0，GPT-6 Astra + Python 数值工具，Black Deck Gold Stake 仅 2 个新鲜种子胜例、无胜率评估；以及 `Arcadi4/balatro-agent`、MCP/CLI 工具）；
- 已知第三方私有 checkpoint 或来源/暗牌保护不清的权重。

## 与我们当前网络的兼容性核对

我们的 `BalatroPolicy`（`work/Forkei-BalatroAI/engine-py/python/policy.py`）核心 ABI：

- `POLICY_ONLY_ABI=1`，启动时强校验；
- `policy.py` 类默认：`d_model=192, n_layers=4, n_heads=6, d_ff=768, d_trunk=1024, d_k=64`；最近实验运行 `bg-local-1221-aids` 实际配置：`d_model=256, n_layers=4, n_heads=8, d_ff=1024, d_trunk=1024`（写文档必须标明是默认还是实验配置）；
- token 布局：hand (32/16) | jokers (16/10) | consumables (8/4) | shop (15/9) | pack (5) | global (1)；
- 动作：action-type 19（obs_r5；旧版 17），play/discard 637 个 <=5-of-10 静态子集（前 218 个 <=5-of-8），以及 sell_joker / sell_consumable / use_consumable / buy(9) / buy_and_use(6) / open_pack(2) / pick_pack(5) pointer heads、autoregressive hand target + STOP、value head；
- 严格 masks；策略只读玩家可见信息；合法动作由原版决定，跳盲等合法行为不得屏蔽。

直接 warm-start 必须同时满足：

1. 输入 feature 宽度和 token 顺序一致；
2. 动作类型和 subset/pointer 语义一致；
3. 输出头维度一致；
4. state_dict key 和 shape 可一一对应；
5. 环境版本和公开信息边界一致。

目前外部候选中没有任何一个满足这五项。最接近的 `aermjue` 仍是 30-token 关系编码 + 48 动作槽位 + 独立 Dueling Q/value heads；AnteZero 是分组实体 token + 自身动作表；wwq 是 JSON 状态 + 697 离散动作。把它们硬塞进当前 `BalatroPolicy` 会产生 shape mismatch 或语义错位，不能当作合法 warm-start。

## 起点对训练的影响与建议

起点不是“完全不敏感”的：它决定初始特征对齐、探索分布、动作合法性边界、价值估计尺度和早期样本效率。但也不能因为外部模型胜率高就直接迁移：不同 ABI 下，强模型提供的只是另一种状态/动作定义下的技能，直接加载无从谈起。

按收益/成本排序，建议：

1. **撤回“优先 aermjue 起点”**：它是黄牌金注、48 宏动作槽位、带 Monte Carlo 战斗模拟/机会树搜索，与蓝牌金注严格掩码 ABI 不同；只保留为跨牌组外部对照（本地 `work/balatro-gold-stake-ai-review/` 的权重不并入主线）。
2. **首选外部对照改为 Attol8/balatro-sim `ppo-blue-gold.pt`**（MIT，release `v1.0-paper` 公开）：目前公开材料里少有的 Blue Deck × Gold Stake 固定 test 面板 + 权重组合（greedy 12.50%、risk-gated 2-ply 21.88%，n=64）。在它自己的 Rust 环境复跑，用来校准我们的评估协议；不并入主线权重，不加进训练输入。
3. **PRNT / MRyrza/PRNT-Balatro-Research 作 Blue Gold 专训参照**：上游 Blue Gold 29.0%（全牌组矩阵）、镜像专训 16.8% vs 16.4%（p≈0.90）、阶段 4 Blue Gold 20.5%（41/200）。用于对照“继续专训是否真的涨”。
4. **Joker-Zero 的 96.875% 只作方法参考**：口径是 Blue Endless Ante-8 completion（DEV-32；TEST-256 92.97%），奖励含清盲/进度 shaping，ABI 不同；不算达标证据。
5. **`wwqcleverghost/balatro-ppo` 可做最小适配试验**：许可证最干净、模型最小，但 Red/White 300 seeds 仅约 2.0%，预期收益低。
6. **AnteZero / AnteZero-16M**：许可证与权重许可分别确认（HF 权重页无独立 license 字段）；作完整外部栈对照，不直接接主线。
7. **不直接接入 laya、Joker-Zero、jackdaw 示例权重、Gambit（无公开权重）**：只作架构/方法参考或独立对照。

## 本轮未做的事

- 未下载或运行任何外部权重（12-21 晚复核同样只读 API/README/release），未改动 `POLICY_ONLY_ABI`；
- 未启动训练、未替换当前 checkpoint、未修改环境动作合法性；
- 未把外部模型动作当作教师标签或隐藏信息输入；
- 未改变此前待办：跳盲奖励偏置修复、温度 pacing、排序动作全复刻、10 小时自迭代、与杀戮尖塔调度兼容等仍按原计划推进。

## 原始资料位置

- 搜索原始结果：`work/model-hunt-1221/q01.json`–`q10.json`
- 候选索引：`work/model-hunt-1221/candidates.json`
- 重点仓库快照：`work/model-hunt-1221/repos/`
- Hugging Face 快照：`work/model-hunt-1221/hf/`
- 网络/观测源码快照：`work/model-hunt-1221/src/`
- aermjue 完整本地验证：`work/balatro-gold-stake-ai-review/balatro_ai/solver_v4/`
- 前期集成评审：`BalatroAI/INTEGRATION_2026-12-19.md`
- 12-21 晚实时复核（取代本文件起点结论）：`BalatroAI/EXTERNAL_RESEARCH_2026-12-21.md`、`work/research/2026-12-21/`
