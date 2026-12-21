# teacher_v2 P0：ESP 候选教师、两步风险搜索、多未来教学

隔离目录：`C:\Users\MI\Documents\ChatGPT\小丑牌\BalatroAI\teacher_v2\`

本模块只在该目录写入，**不修改主训练代码、不修改底层奖励函数、不启动 GPU 训练**。全部功能离线、CPU、可单测。

## 文件

| 文件 | 作用 |
|---|---|
| `stats.py` | `StageStats` 阶段耗时统计（`candidates / rollouts / wall_s / ms_per_candidate / ms_per_rollout`）与 `coverage()` |
| `teachers.py` | ESP 规则专家候选：调用引擎公开 `vec.expert_actions`，动作映射、`answered/illegal/coverage/rule_histogram`、耗时 |
| `search.py` | Attol8 风格 `two_step_search`、Apotheosis 风格 `multi_future_compare` / `multi_future_teaching`、`esp_world_distribution` |
| `__init__.py` | 包导出与 `VERSION` |
| `tests/test_teacher_v2.py` | 不依赖 GPU 的 unittest 离线测试 |

## 快速接入

使用引擎现有 venv：

```python
import sys
sys.path.insert(0, r"C:\Users\MI\Documents\ChatGPT\小丑牌\BalatroAI")
import balatro_env as be
from teacher_v2 import (
    expert_candidates, two_step_search, multi_future_compare,
    esp_world_distribution,
)

cfg = {"obs_version": 5, "unlock_mode": "full", "stake": 8, "deck": "blue"}
vec = be.BalatroVecEnv(16, cfg, threads=1)   # 建议使用独立/临时评估 vec
vec.reset_arrays([101, 102, 103, 104])       # 仅用于重置；评估内部不读取真实种子作为特征/标签

# 1) ESP 候选教师（当前公开状态）
cand = expert_candidates(vec, lanes=[0, 1])
# cand.actions: 已映射的引擎动作 dict（None 表示未回答/非法，绝不伪造）
# cand.stats: candidates/answered/illegal/coverage/rule_histogram/wall_s/ms_per_candidate/phases

# 2) Attol8 风格两步风险搜索
#    candidates 可为动作 list、ExpertCandidates，或 None（现场问 ESP 根状态）
two = two_step_search(vec, root_lane=0, candidates=[cand.actions[0], cand.actions[1]], seed=7, horizon=2)
for pair in two["pairs"]:
    # pair 结构：candidate 第一动作 + 同策略 ESP 第二动作/终止标记/原始引擎奖励
    print(pair["pairing"], pair["terminal"], pair["engine_reward_sum"])

# 3) Apotheosis 风格多未来教学（公开信息重采样，同世界配对比较）
#    注意：two_step_search 会修改所有 lane；真实接入时每个阶段用独立 scratch vec，
#    或在调用前重新 restore 到根局面。
multi = multi_future_compare(
    eval_vec, root_lane=0,
    candidates=[act0, act1], worlds=4, seed=42, horizon=2,
)
# multi["samples"]: 每个 candidate x world 一条教学样本
# multi["by_world"]: 同一 synthetic world 下的候选配对
# multi["pairwise"]: candidate 两两比较（metric 是 raw engine reward sum，仅评估）
# multi["stats"]: candidates/rollouts/coverage/terminal/wall_s/ms_per_candidate/ms_per_rollout/phases

# 4) ESP 在不同公开重采样世界中的经验动作频率
dist = esp_world_distribution(eval_vec, root_lane=0, worlds=8, seed=99)
```

## 返回值与统计

所有阶段统计来自 `StageStats.as_dict()`，至少包含：

```json
{
  "stage": "two_step_search",
  "candidates": 2,
  "rollouts": 2,
  "wall_s": 0.052,
  "ms_per_candidate": 26.3,
  "ms_per_rollout": 26.3,
  "answered": 2,
  "illegal": 0,
  "unanswered": 0,
  "coverage": 1.0,
  "fallback_second": 0,
  "terminal": 0,
  "phases": {"restore": 0.0004, "first_step": 0.0004, "expert_second": 0.0499, "second_step": 0.0005}
}
```

`ms_per_candidate` 是该阶段按候选数摊销的墙钟时间；`ms_per_rollout` 按 rollout 数摊销。每阶段 `phases` 给出恢复、推理、步进等子阶段耗时。多未来教学的 `rollouts = candidates × worlds`。

## 公开信息与安全边界（必须知悉）

1. **不使用真实种子/未来牌序/暗牌真值作为输入或标签。**
   - 多未来重采样只通过引擎公开接口 `vec.restore(..., world_seeds=...)` 生成 synthetic world；
   - synthetic seed 由调用者 `seed` 与本地 `world_index` 经 SplitMix64 派生，输出只保留 `world_index`（本地不透明序号），不输出 seed；
   - 输出中的 `root_public_state` 仅白名单公开字段；`state_key` 是公开 obs/mask 的 SHA-256 摘要；不输出未来牌序。
2. **ESP 没有原生概率分布。**
   - 引擎 `expert_actions` 每次只返回一个确定动作和 rule id；
   - `esp_world_distribution` 的 `empirical_frequencies` 是“公开信息重采样世界中的经验动作频率”，明确标记 `empirical_over_public_resampled_worlds_not_engine_probability`，不是伪造的模型概率。
3. **专家记忆无法安全克隆（已明确降级）。**
   - Rust `Expert` 的 visit/shop_actions/rerolls/committed_buy/最近决策等私有记忆**不在 `snapshot/restore` 中复制，也不会因同 episode restore 而重置**；`ExpertBank::run` 只在检测到新 episode 时 `new_game`。
   - 因此两步搜索的第二步 ESP 保留同 lane 的连续记忆；多未来的不同 rollout 之间可能共享 lane 专家记忆，**不能声称克隆了根状态专家记忆**。结果中的 `degradation.expert_memory_isolated = false` 和 `limitations` 明确记录这一点；请使用独立 scratch vec 或干净 lane 做严格隔离实验。
4. **终局/不可快照局面的降级。**
   - 若根 lane 是 `done/held_done`，引擎拒绝 `snapshot`；接口不伪造结果，返回 `reason="root_lane_done_cannot_snapshot"`、`stats.candidates=0` 和 `degradation`。
   - 第二步 ESP 未回答/非法时，若第一步未终局，会用显式 `fallback_first_legal` 继续，并记录 `answered=false`、`illegal` 和 `fallback_second`，不会冒充 ESP 成功。
5. **奖励函数不动。**
   - 两步/多未来中的 `engine_reward_sum` 是引擎逐步原始 reward 的评估侧相加，字段标记 `raw_engine_reward_eval_only`；不是训练奖励重定义，也不改训练代码。
6. **会修改传入 vec 的所有 lane。**
   - 为了批量 `vec.step`，所有 lane 会被 restore/step；请传入独立 scratch/eval vec。函数结束保留最后一批评估状态，不保证原根状态仍在。

## 文件级接入建议

- 现有训练/评估循环可先调用 `expert_candidates` 产出候选并记录覆盖率；
- 风险层调用 `two_step_search`，只对通过覆盖率检查的候选进入第二步；
- 教学数据层调用 `multi_future_compare`（别名 `multi_future_teaching`），用 `samples` 作为公开信息配对样本、用 `pairwise` 作为评估侧候选比较；
- 统计直接消费各返回值的 `stats`，按 `ms_per_candidate` / `ms_per_rollout` / `coverage` / `fallback_second` 监控效率与降级比例。

## 离线测试

```powershell
& 'C:\Users\MI\Documents\ChatGPT\小丑牌\work\Forkei-BalatroAI\engine-py\.venv\Scripts\python.exe' `
  -m unittest discover -s 'C:\Users\MI\Documents\ChatGPT\小丑牌\BalatroAI\teacher_v2\tests' -v
```

测试覆盖：动作映射（含 The Death 顺序保持）、ESP 统计、公开观测 restore 一致性、两步候选配对、终局显式降级、多未来分批/配对/无隐藏种子字段、经验分布标记；全部 CPU、无 GPU 训练。
