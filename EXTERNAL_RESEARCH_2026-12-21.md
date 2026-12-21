# 【已读 2026-12-21 · 知夏】外部公开模型与资料实时检索（蓝牌金注 ≥95% 目标）

访问日期：2026-12-21（北京时间 22:30–23:30 左右）。  
检索者：知夏。本文件取代 [MODEL_HUNT_2026-12-21.md](MODEL_HUNT_2026-12-21.md) 的旧“优先起点”结论；旧广搜的仓库清单仍可作索引，但起点建议以本文件为准。

目标锚点（[AGENTS.md](AGENTS.md)）：在固定蓝牌（Blue Deck）、金注（Stake 8）、全解锁、玩家可见信息、`POLICY_ONLY_ABI=1`、严格合法掩码自对弈条件下，训练并独立验证整局通关率 ≥95%。独立胜率只认整局通关率；外部模型、搜索或不同牌组/赌注的成绩只作对照。

## 0. 结论

1. **没有一个公开模型或公开成绩，能在“蓝牌 + 金注 + 仅玩家可见信息 + 严格合法掩码 + 无外部搜索”口径下独立验证 ≥95%。**
2. **没有发现可以直接 `load_state_dict` 载入当前 `POLICY_ONLY_ABI=1` `BalatroPolicy` 的公开权重。** 每个候选的观测宽度、token 布局、动作集合都不同。
3. 外部目前最强的、可核实的 Blue Gold 数字，来自不同口径：PRNT 全牌组金注矩阵 Blue 29.0%；AnteZero v0.2.0 无搜索约 24%；PRNT 镜像专训 14.2–20.5%；Balatro-Sim `ppo-blue-gold.pt` 无搜索 12.50%、加 2 层搜索 21.88%；社区榜单只有一条 Blue Gold 记录 64.50%（方法未公开）；Jay solver 用选择性搜索到 82.71%（权重不随仓库分发）。
4. Joker-Zero 的 96.875% 是 **Blue Deck Endless** 的“过 Ante 8 率”（DEV-32），TEST-256 为 92.97%，不是固定 Blue Gold 整局通关率，且奖励含清盲/进度 shaping、ABI 是 2,284 维全局观测 + 255 实体池 + 4,090 语义动作，与当前规则不兼容。
5. 因此外部的可用价值在**方法、评测协议和对照基线**，不是可挪用的权重。可直接吸收的：Balatro-Sim 的 untouched test 面板 + 配对 McNemar、`survival-shaping trap` / `synthetic curriculum win dilution` 两条失败模式（与我们切到纯终局奖励一致）、risk-gated 2-ply 信息集搜索（作独立评估/上界工具）、jacksoncmu 的每注 570/600 新鲜种子门槛（=95%，但它是红牌，且未达到）。

## 1. 搜索来源与检索词

- GitHub REST search：仓库搜索词 `balatro ppo`、`balatro solver`、`balatro gold`、`balatro rl`、`balatro blue`、`balatro winrate`；代码搜索 `"blue gold" 95`、`"blue gold"`、`gold 95`。原始 JSON 在 `work/research/2026-12-21/gh_*.json`、`code_*.json`。
- Hugging Face API：`models?search=balatro`、`spaces?search=balatro`、`datasets?search=balatro`、`models?search=balatro+rl`。原始 JSON：`hf_*.json`、`hf/`。
- arXiv API：`all:balatro`（2 条）。原始 JSON：`arxiv_balatro.json`。
- OpenAlex、Semantic Scholar：`openalex_balatro.json`、`semanticscholar_balatro.json`。
- DuckDuckGo / Bing HTML：`ddg_*.html`、`bing_*.html`。
- 重点仓库逐一下载 README/release/tree 快照：`work/research/2026-12-21/repos/`、`trees/`。
- 另有上一轮本地快照 `work/model-hunt-1221/`（`q01.json`–`q10.json`、`candidates.json`、`repos/`、`hf/`、`src/`）和 `work/balatro-gold-stake-ai-review/`，只在本文标注处引用。
- 网络不稳定：多次出现 TLS handshake 失败、GitHub `EOF`、超时；重试后大部分关键页面拿到了，但**不是穷尽检索**（见 §4）。

## 2. 实时确认的候选总表

“实测”列只写公开材料里可核对的数字与样本数。“能否作当前主线起点”只看四件事：口径（蓝/金/整局）、ABI 兼容、权重许可、是否附搜索/外部模型。

| 候选 | 许可 / 权重 | 口径与公开成绩 | 用搜索或外部模型？ | 能否作当前主线起点 |
|---|---|---|---|---|
| **Attol8/balatro-sim** `v1.0-paper` | MIT 徽章 + LICENSE；release 公开 5 个权重（`ppo-blue-gold.pt` 14.4 MB，合计约 116 MB） | 未动过的 test：Blue Gold `n=64` greedy **12.50%**、risk-gated 2-ply **21.88%**；Red Gold 6.25%→12.50%；合计 Gold `n=128` 9.38%→17.19%（McNemar p=0.0213）；15 副牌白注 generalist 90.8%（1,920 局）；Plasma Endless Ante-8 71.9%→89.1% | 有：2-ply 信息集搜索（greedy 列无搜索）；训练另有 asymmetric critic | 不能直接载入。ABI=自己的 Rust 模拟器 + entity transformer；需要它的 `pyenv`/torch 栈才能跑。可作独立对照或方法来源 |
| **DYHAI/Joker-Zero** | MIT；release 公开（约 74 MB/份） | Blue **Endless** 1.06B 步：DEV-32 Ante-8 completion **96.875%**、均值 final Ante 11.22；TEST-256 **92.97%**、均分 2,600,002；另有 1.48B Blue Golden 续训（80% Gold + 20% 低注） | 无搜索；奖励含清盲/进度 shaping | 不能。口径是 Endless Ante-8 完成率而非 Blue Gold 整局通关率；观测 2,284 全局值 + 255 实体池 + 4,090 语义动作 |
| **MRyrza/PRNT-Balatro-Research** `v1.0.0` | 镜像挂 upstream MIT（`LICENSES/PRNT-MIT.txt`，commit `e10c2ec`）；release 11 个资产约 614.9 MB | 阶段 4 金注分牌组 latest：Blue 17.0%；`best.pt` EMA Blue Gold **20.5%（41/200）**；Blue Gold 单牌组专训 `latest.pt` EMA **16.8%（84/500）** vs 基线 16.4%（82/500），配对 p≈0.90 无显著提升；阶段 4 全牌组 Gold 最佳 EMA 7.97%、White 79.67% | 无搜索；README 记录 Qwen L1 重排试验无提升 | 不能直接载入（PRNT 系 ABI）。可作 Blue Gold 专训参照与“继续专训不一定涨”的反例 |
| **njiedev/PRNT** | MIT；仓库无权重 | Gold 17.7% ±1.4%（3,000 局）、Blue Gold 29.0%、White 92.9%（1,500 局） | 无搜索 | 同上，只作对照 |
| **namecallfilter/antezero** `v0.2.0` | MIT；release `antezero-v0.2.0.pt` 37.5 MB | 无搜索：White 约 94%、Gold 约 12%（15 牌组×8 注约 122,880 局）；README 现版：Blue White 99%、**Blue Gold 24%** | 无 lookahead | 不能直接载入；master 与 v0.2.0 布局不同，必须锁 commit 跑它的环境 |
| **edward-baker05/balatro-leaderboard** | —（数据仓库） | 目前仅 1 项目 15 条：`dukky` Blue Gold **64.50%**，1,000 局，mean ante 7.44，2026-12-05，无方法/牌序/种子细节 | 未知 | 只能当外部自报；不能当独立验证 |
| **JayJiangEcon/balatro-solver** | MIT；权重不随仓库分发（用 Walter U33550 权重 + Jackdaw） | 2,880 matched starts 全牌组 Gold raw 62.08%、`D-finish` 67.50%；Blue Gold raw 79.65%、`D` **82.71%**（1,440 starts） | 有：选择性搜索 | 不能：搜索成绩不计入掩码模型口径，权重也不公开 |
| **happyPydog/AnteZero-16M**（HF） | 上游软件 MIT，权重页无独立 `license:` | 固定 8,010 局金注 44.99%（全牌组），Blue Gold 65.36%；1.31B env steps | 无搜索贪心 | 权重许可需作者确认；评估面板在开发期重复使用，非独立验证 |
| **aermjue/balatro-gold-stake-ai** | MIT；仓库带 4 个权重 | **黄牌** Gold：400 盲测 61.75%（247/400），100 局真机 66/100；48 合法动作槽位 + Monte Carlo 战斗模拟 + 概率机会树搜索 | 有（模拟/搜索） | 不能当 Blue Gold 起点：牌组不同、ABI 不同（30-token 关系特征 + 48 宏动作槽位） |
| **PrimalMentat15/Gambit** | MIT；权重在 gitignore，无 release 权重 | 2.86M 策略，White Stake 15 牌组均值 78.5%、Red 82.3%（每牌组 1,024 held-out seeds，greedy） | greedy 评测 | 无公开权重；方法/工程参考 |
| **oliverhutch2021/AlphaBalatro** | LICENSE 开头 MIT（API 为 NOASSERTION）；无可下载权重 | Red Deck：White 94.39%、Gold **16.45%**（README 表；仓库元数据另写约 18.7%，以 README 为准） | 零搜索 | 不同牌组、无权重 |
| **dvermaas/balatro** | 未识别到许可证；代码为主 | 纯代码基线（无 JEV）在两个 2,000 种子集上 **62.7% / 62.9%**（默认 Red/White，mean ante 7.48）；依赖商店前瞻与 JEV LLM 调用栈 | 有：前瞻 rollout、可选 JEV | 不可用；只作商店预估思路参考 |
| **Attol8/balatro-ai** | AGPL-3.0；LLM 工具型 bot | GPT-6 Astra：Black Deck Gold 2 个新鲜种子各 1 胜；无胜率评估 | 有：数值工具 + LLM | 不是掩码策略权重；不可作为起点 |
| **wwqcleverghost/balatro-ppo** | HF `license: mit`，权重公开 | 960k 参数；Red/White 300 seeds 约 2.0% | 无 | 可作“干净许可小权重”适配试验，但成绩很低、ABI 不同 |
| **jacksoncmu/balatroAI** | 无许可证（52 KB） | Red Deck White：便携 checkpoint 207/600 = 34.5%；每注门槛 570/600（=95%）只是晋级规则，尚未达到 | 其 Jackdaw 课程用编译搜索 | 无许可；值得参考的是它复用 Forkei packed Rust env 和“每注 600 局×2 批次”的门槛设计 |
| **bapbapbapbap/balatro-headless** | MIT | AnteZero v0.2.0 学生，Gold 全牌组约 6.77% | 无 | 只作工具/评估环境参考 |
| **TylerFlar/jackdaw-balatro** | MIT | 仿真器 + MaskablePPO 示例（2.5 MB 级 MLP），无可比强策略 | — | 仿真/测试参考 |
| **taggarttufte/balatro-rl** | 无明确许可证，已归档 | 历史峰值约 2.35%，奖励 shaping 明显 | — | 不纳入 |
| **LKRCharon/balatro-research** | 仓库树无 LICENSE 文件 | Blue Gold 策略研究，公开结果多为 13 局训练集或少量 adaptive episodes | 人工审查 | 不作成绩引用 |
| **Steven10429/laya-balatro**（HF） | Apache-2.0；4 个约 399 MB 权重 | 421M 文本决策模型；真实胜例是 Red/White，随机种子胜率很低 | 文本打分 | 不纳入 |
| **arXiv 2610.39049v1** | 论文 | Rust 模拟器 + 动态合法掩码 + 两策略 PPO；首盲 >99%，平均最高 ante 约 3/8 | 无 | 方法参考；不是整局成绩 |
| **arXiv 2605.24539v2 DemoEvolve** | 论文 | Balatro harness 演化框架 | — | 与策略目标无关 |

## 3. 重点候选详述

### 3.1 Attol8/balatro-sim（本轮最重要的新发现）

- 仓库：<https://github.com/Attol8/balatro-sim>；release <https://github.com/Attol8/balatro-sim/releases/tag/v1.0-paper>（2026-11-27 发布，5 个权重资产，合计约 116 MB，明细见下）。
  - 资产实测（release API）：`m9-exit-g1.pt` 34.8 MB、`ppo-blue-gold.pt` 14.4 MB、`ppo-plasma-endless-120m.pt` 20.7 MB、`ppo-plasma-endless-180m.pt` 20.8 MB、`ppo-red-gold-v2.pt` 23.7 MB；下载计数 2–4。
- 论文题目："Balatro-Sim: Breaking the Shop Bottleneck with Asymmetric RL, Test-Time Search, and Endless Scaling"（Jacopo Attolini, 2026）。README 声明干净室实现、不含游戏资源，MIT。
- 与我们目标直接相关的数字（README“Untouched test panels”）：
  - Blue Deck Gold Stake `n=64`：greedy 12.50%（8 胜）→ risk-gated 2-ply 21.88%（搜索 8.5 s/局）。
  - Red Deck Gold Stake `n=64`：6.25% → 12.50%。
  - 合并 Gold `n=128`：9.38% [5.4, 15.7] → 17.19% [11.6, 24.7]，McNemar p=0.0213。
  - 0.54M generalist：15 副牌白注 90.8%（1,920 局）；暴露 Gold 的 Rental 经济悬崖：77% 贪心失败死在 Ante 1–5、囤 ¥20.3、`SWAP` 使用率 0.00%。
  - Plasma Endless `n=64`：Ante-8 71.9%→89.1%（p=0.0127），Ante 12+ 3.6×。
- 可借的方法（不需要它的权重）：
  1. **untouched test 面板 + 固定种子 + 配对 McNemar / CI**：与用户“独立验证只认整局通关率”一致；我们下一轮独立验收应固定种子表、预先定门槛。
  2. **`survival-shaping trap` 与 `synthetic curriculum win dilution`**：README 列为五个可复现 RL 陷阱之一。这直接支持我们 2026-12-21 切到 16 字段纯终局奖励契约（shaping 全 0，通关 +1、失败 −1）。
  3. **asymmetric critic**：特权信息只进 critic、不进 policy。若考虑，必须先确认它不违反“策略只看玩家可见信息”；策略输入张量不变才谈得上采用。
  4. **risk-gated 2-ply 信息集搜索**：作为离线评估/上界工具可以借，不能计入“掩码模型独立通关率”。
- 为什么不能作当前起点：它需要 `maturin` 构建 Rust 模拟器 `pyenv`，用 `rl/` 里的 entity transformer；state_dict、tokenization、动作空间与我们的 `obs_version=5`、19 类动作 + 637 子集 + pointer heads 完全不同，直接加载会 shape mismatch。

### 3.2 DYHAI/Joker-Zero（本轮唯一出现“96.875%”的仓库）

- 仓库：<https://github.com/DYHAI/Joker-Zero>；相关 release：`joker-zero-flash-inf-blue-best-1060m-20261216`、`joker-zero-flash-inf-blue-golden-first-1480m-20261217`。
- 当前验证的最佳 checkpoint 是 **1.06B 步 Blue endless**：DEV-32 均值 final Ante 11.21875、**DEV-32 Ante-8 completion 96.875%**、**TEST-256 Ante-8 completion 92.97%**、TEST-256 均分 2,600,002。
- 另有从 1.472B 继续的 Blue-only endless 续训（+1B 决策），验证为 Gold Stake Blue DEV-32 每 10M 决策；训练时 80% Gold + 20% 低注，但**公开数值仍是 endless 完成率**，不是固定 Blue Gold 整局通关率。
- 为什么不能算：口径不同（endless continuation / Ante-8 completion）；奖励含清盲与进度 shaping；观测 2,284 全局值（含 255 张公开牌库记录 + 64 个有序标签）+ 255 实体池 × 88 特征 + 1 Global Token；动作 4,090 个语义动作；训练规模 1B+ 步。迁移到我们的 ABI 要重写而不是加载。

### 3.3 PRNT 与 PRNT-Balatro-Research

- 上游 <https://github.com/njiedev/PRNT>（MIT）：Gold 17.7% ±1.4%（3,000 局）、White 92.9%（1,500 局）、Blue Gold 29.0%；README 还注明它不把使用手写排序求解器的 BalatroAI（22.8% Red Gold）计入。
- 镜像 <https://github.com/MRyrza/PRNT-Balatro-Research>：基于 PRNT commit `e10c2ec`，release `v1.0.0` 11 个资产（约 614.9 MB）：stage1–4 `best/latest`、`blue_gold1` 的 `best/latest`、`demo-ckpt-10.49M.pt`。
  - 阶段 4 最佳 EMA：全牌组 Gold 7.97%，White 79.67%；Blue Gold latest 17.0%。
  - Blue Gold 单牌组专训（12-20，从阶段 4 `best.pt` 续训到 175,046,656 步）：同一 500 种子集上 `latest.pt` EMA 84/500=**16.80%**，基线 16.40%（82/500）；配对“都赢 52 / 仅基线 30 / 仅专训 32”，p≈0.90，无显著提升。
  - README 记录 Qwen L1 宏观重排试验无提升；旧 README 的 Red/White 96.88% 已删除，现 v0.3.1 没有可核实的公开 Blue Gold 成绩。
- 对我们的用法：证明“在 16% 附近只对 Blue Gold 专训 5000 万步并不自动起飞”；失败案例文档（`gold-failure-analysis.md`）可作失败模式参考。

### 3.4 社区榜单与求解器

- <https://github.com/edward-baker05/balatro-leaderboard> 的 `data/results.json`：只有 `dukky` 一个项目，15 条；Blue Gold 64.50%（1,000 局，mean ante 7.44，2026-12-05，game 1.0.1o）。没有代码、方法、种子信息；不能作为可复现证据。
- JayJiangEcon/balatro-solver（MIT）：基于 Walter U33550 权重与 Jackdaw；Matched starts 2,880：全牌组 Gold raw 62.08%→`D-finish` 67.50%；Blue Gold 1,440 starts raw 79.65%→`D` 82.71%。权重不随仓库分发；搜索成绩不属于掩码模型口径。

### 3.5 其它仓库速记

- aermjue：**黄牌**，见 [MODEL_HUNT](MODEL_HUNT_2026-12-21.md) 的降级说明。
- Gambit：White Stake；权重在 gitignore（`train/runs/m12/ckpt_2202009600.pt`），无 release；15 牌组均值 78.5%、Red 82.3%，1024 held-out seeds/牌组。
- dvermaas：无许可证；默认 Red/White，62.7%/62.9% 纯代码基线；JEV 工具链成绩不单独采信。
- jacksoncmu：无许可证；复用 Forkei 的 packed Rust 向量环境 + PPO；Red/White 便携权重 207/600；课程门槛 570/600 尚未达到。它证明 Forkei 栈可被外部复现，不提供可借的 Blue Gold 权重。
- Attol8/balatro-ai：LLM（GPT-6 Astra）+ Python 数值工具，Black Gold 2 个新鲜种子胜例，AGPL-3.0，不是掩码策略权重。
- idIing/jackhammer（MIT）：固定种子 + 钉 commit 的 Jackdaw 裁判台，三个基线 0/240 胜，最大 mean highest ante 3.196。可借评测协议。
- yusufozdil/Ai-Learns-Play-Balatro（MIT）：元数据存在；README 多次 `EOF` 未取到，未核验（列 §4 未完成项）。
- PyPI/纸面之外：HF 上 `balatro` 相关模型除 AnteZero-16M、laya、wwq 外，其余为 OCR/图像/UI 检测，不是策略。

## 4. 本轮未核验 / 限制（下次可补）

- GitHub code search 命中的仓库尚有未逐个看的：`kody-w/localFirstTools`、`kody-w/localtoolsdev`、`Imadeacoolthing/imadeacoolthing.github.io`、`manwhar/BalatroEngine`、`HytroZero/balatro-mcp`、`its-luq/Neuro-Sama-Balatro`、`yusufozdil/Ai-Learns-Play-Balatro`（README 未取到）、`F178/Balatrauto`、`nickzltk/barlo`、`yusufozdil` 等。从 code search 命中上下文看，多数是 README 引用、翻译/工具或噪声；不做“没有其它候选”的断言。
- GitHub API 多次 EOF/TLS 失败：`Attol8/balatro-sim` 的 repo 元数据未成功落盘（README 与 release API 已拿到）；`PrimalMentat15/Gambit` 的 Release 列表调用失败（tree 已确认无权重文件）。
- `trees/namecallfilter__antezero.tree.json` 下载失败（README 与 release 已拿到）。
- 没有下载任何候选权重到本机，没有运行它们的推理。所有数字均来自仓库 README / release / 论文，而非本地复算。

## 5. 证据文件

- 搜索原始结果：`work/research/2026-12-21/gh_*.json`、`code_*.json`、`hf_*.json`、`arxiv_balatro.json`、`openalex_balatro.json`、`semanticscholar_balatro.json`、`ddg_*.html`、`bing_*.html`
- 榜单：`work/research/2026-12-21/balatro_leaderboard_results.json`
- 仓库快照：`work/research/2026-12-21/repos/`（含 `Attol8__balatro-sim.README.md`、`DYHAI__Joker-Zero.README.md`、`MRyrza__PRNT-Balatro-Research.README.md`、`njiedev__PRNT.README.md`、`namecallfilter__antezero.README.md`、`aermjue__balatro-gold-stake-ai.README.md`、`PrimalMentat15__Gambit.README.md` 等）
- Release 快照：`work/research/2026-12-21/repos/Attol8__balatro-sim.releases.json`、`release_joker-zero-flash-inf-blue-golden-first-1480m-20261217.json`、`DYHAI__Joker-Zero.releases.json`、`MRyrza__PRNT-Balatro-Research.releases.json`
- 目录树：`work/research/2026-12-21/trees/`
- 上一轮广搜：`work/model-hunt-1221/`
- 前期集成评审：[INTEGRATION_2026-12-19.md](INTEGRATION_2026-12-19.md)