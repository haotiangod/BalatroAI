# 蓝牌金注 v1

## 实验条件

蓝牌、金注 8、全解锁，150 张小丑牌均贴金的档案假设写入 `profile.json`。模拟器使用不额外筛选的种子流。所有数据由 Rust 环境产生。档案声明不涉及读取或修改游戏存档。

网络使用第 5 版观测，启用自动排序和合法出牌的即时得分预览。预览属于模拟器提供的辅助信息。不同辅助条件下的结果应分开报告。出牌分数偏置从 32 开始，在 200 万步内降到零并固定。弃牌偏置初始为 16，之后由优化器学习，未采用相同退火。关闭预览的独立实验应从头启动并传入 `-NoPreview`。

| 模式 | 进度奖励 | 击败第 8 底注 Boss | 失败 | 正常全打通关合计 |
| --- | --- | --- | --- | --- |
| ante（默认） | 首次击败更高底注的 Boss +0.1 | 额外 +1 | 终止步 −1 | 1.8 |
| blind | 每次实际清除盲注 +0.1 | 额外 +1 | 终止步 −1 | 3.4 |

奖励总和未折现。跳过的盲注没有清除奖励。降底注后再次打过已奖励的层级不会重复获得底注奖励。失败保留之前的进度奖励。两种模式都关闭了分数、超额分数、金钱、牌堆质量和步数奖励。两组奖励密度和总量均不同，请在相同种子上比较游玩表现，避免直接比较累计回报。

## 从同一检查点分组

相对路径以 `../work/Forkei-BalatroAI/engine-py` 为基准。以下例子使用本机保留的 3,899,392 步旧检查点。只加载来源可信的检查点。初次训练可先按 README 创建模型，再换成自己的路径和更大的总步数。

```powershell
$base = 'runs/blue-gold-v1-prior-5m/checkpoints/latest.pt'
foreach ($amp in 'fp16','bf16') {
    .\run_blue_gold_v1.ps1 -Resume $base -RunDir "runs/bg-speed-$amp" -RewardMode blind -Amp $amp -TotalSteps 4063232 -LrHorizon 5000000 -EvalEvery 5000000 -EvalN 128
}
.\run_reward_pair.ps1 -Checkpoint $base -Name bg-pair-5m -Amp fp16 -TotalSteps 5000000 -EvalN 500
```

- 每次更新采集 128 × 128 步，微批量 1,024，优化器批量 8,192。总步数按完整更新向上取整。两项速度实验各 10 次更新，分析时去除前两次预热。速度包含指定区间内的暂停和存盘，活跃速度只计算采样与学习。
- 奖励实验串行运行，检查起点文件的 SHA-256，一组按底注结算，一组按盲注结算。两组都加载原优化器、相同的学习率计划和环境种子起点。共同起点已经接受过盲注训练，因此本实验检验中途切换奖励的影响。
- `-Resume` 继承总步数、优化器、出牌退火计划以及已有的种子游标和梯度缩放值。`-InitModel` 仅载入权重，重新开始计步。旧检查点若没有环境游标，起始序号按 `EnvSeedStart + global_step + NEnvs` 估计。恢复会重新开局，不保存未完对局或全部随机状态。
- 训练期使用 DEV。独立验证用 TST，在相同精度下按种子逐局配对。评估采用贪心策略，最多允许连续两次移动小丑牌。存在截断时单列报告并跳过差异估计。配对的近似 95% 区间只反映评估种子的波动，单次训练无法估计跨训练种子的波动。

## 查看结果

```powershell
$engine = '..\work\Forkei-BalatroAI\engine-py'
$py = "$engine\.venv\Scripts\python.exe"
& $py .\compare_training.py "$engine/runs/bg-speed-fp16" "$engine/runs/bg-speed-bf16"
foreach ($mode in 'blind','ante') {
    $run = "runs/bg-pair-5m-$mode"
    .\eval_blue_gold_v1.ps1 -Checkpoint "$run/checkpoints/final_model.pt" -Panel TST -N 1000 -Amp fp16 -OutCsv "$run/tst.csv"
}
& $py .\compare_training.py --panel "$engine/runs/bg-pair-5m-blind/tst.csv" "$engine/runs/bg-pair-5m-ante/tst.csv"
```

`phase_percent` 依次表示动作推理、模拟器步进和参数更新的耗时占比。CPU 核心等效用量为进程 CPU 秒除以活跃秒，包含多线程工作。显存保留峰值来自训练进程的 PyTorch 分配器。使用 `--usd-per-hour` 估算费用时，请传入**相同云实例**实测得到的运行目录和该实例的小时价。
