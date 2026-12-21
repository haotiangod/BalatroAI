# 【已读 2026-12-19 · 知夏 ↺2026-12-19 · 过期】分支决策反馈网络（草稿）— 养成长小丑 / 死神复制蓝蜡

> 本页指定牌组和策略的实验分组已停用。当前实现按随机位置和策略自行采样，见[自训练复核](SELF_TRAINING_2026-12-19.md)。

日期：2026-12-19　状态：**设计草稿，尚未实现**（本文件不改变任何正在运行的训练）

## 0. 原则
- 绝不强迫 AI 出牌：不设“最优解”，引擎不替策略排序、不替策略选目标。
- 不改底层奖励函数。
- 分支只提供 **额外的价值/优势估计信号**（辅助反馈），动作仍由策略自己采样。
- 算力有限：分支数量硬性上限，超预算就跳过，不做指数展开。

## 1. 三条实验臂（配置开关，独立可复现）
| 臂 | 反馈对象 | 说明 |
|---|---|---|
| A | 养成长小丑 | Ceremonial Dagger / 蓝蜡 / Blueprint / Brainstorm 等“成长位置”相关决策 |
| B | 死神复制蓝蜡 | Death 的两个目标点击顺序（ordered_targets=True 已保留） |
| C | A + B | 合并反馈 |

## 2. 机制（轻量）
1. **决策触发点**：只在候选分支真实存在时触发（例如存在 MoveJoker 可改变成长小丑/Blueprint 的相对位置；或手上有 Death 且有可复制目标）。每步至多 1 个触发点。
2. **候选预筛**：用当前的 policy 概率 / value head 取前 K 个候选，K=2~3，硬上限。
3. **短程前瞻**：对每个候选调用已有的离线两步/多步统计（`engine-py/python/p0_learning.py` 的 `offline_two_step_stats` / `offline_multi_future_stats`），不做环境克隆爆炸。
4. **反馈汇入**：把候选之间的相对价值差作为一个小的辅助优势修正，只作用于对应决策节点；不覆盖采样动作。
5. **预算**：每局分支评估 ≤ 16 次；每次 update 分支时间 ≤ 5% 的 train 时间；超时静默降级为不触发。

## 3. 需要记录
`branch_arm`, `branch_triggers`, `branch_candidates`, `branch_ms_total`, `branch_skipped_budget`，写入 run 目录的 csv，用于验证“是否真的更快/更值”。

## 4. 复用的已有件（先读再改）
- `p0_learning.py`：`offline_two_step_stats`, `offline_multi_future_stats`, `ExpertBCBatch`
- `BalatroAI/shop_worlds.py`, `shop_budget.py`：候选枚举与预算思路
- `run_core.py`：活跃对局压缩（让分支评估也走紧凑推理）
- 旧实验臂在 `work/exp-p0p1/order-arms/`，**带 auto_order=true，不可直接沿用**

## 5. 验证顺序
1. 先做 A 臂关掉 B（最小实现、离线单测：分支数量不超限、不改变动作分布）。
2. 训练稳定后开 C 臂做 1 小时对照，看 branch_ms 占比与 entropy/explained_var 变化。
3. 不做胜率对比，只看训练行为与效率。
