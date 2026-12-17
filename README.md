# BalatroAI · 蓝牌金注自对弈

目标是在固定蓝牌、金注和全解锁条件下，用模拟器自对弈训练能击败第 8 底注 Boss 的策略。评估先看通关率，同时报告到达的底注和清除的盲注数。训练不读取真人存档或操作记录。

本仓库保存训练入口、分析工具和对 [Forkei/BalatroAI](https://github.com/Forkei/BalatroAI) 的改动。上游版本固定为 `227a83b75a53a277c4aeac2636b6c3f3a01fe823`，对应许可见 [patches/LICENSE](patches/LICENSE)。原版游戏文件、模型和逐局记录均不随仓库分发。已有模型需从可信的本地备份另行恢复。

## 准备环境

以下命令在 Windows PowerShell 7 下运行。开发机使用 Python 3.12、Rust MSVC、Visual Studio C++ 生成工具、uv 和支持 CUDA 的 NVIDIA 驱动。进入本仓库根目录后，在**首次安装**时执行以下步骤。已有可用环境时可直接运行验证命令。

```powershell
.\prepare_engine.ps1
Push-Location ..\work\Forkei-BalatroAI\engine-py
uv venv .venv --python 3.12
$env:VIRTUAL_ENV = (Resolve-Path .venv).Path
uv pip install --python .venv maturin==1.16.0 numpy==2.5.5 psutil==7.2.2
uv pip install --python .venv torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\maturin.exe develop --release --locked
Pop-Location
```

脚本把模拟器放在本仓库的同级目录 `work/Forkei-BalatroAI` 中。准备脚本会检查版本并尝试识别已经应用的补丁。修改 Rust 源码后需重新构建扩展。训练或评估时请使用同一个 Python 环境。

## 验证

```powershell
$engine = '..\work\Forkei-BalatroAI\engine-py'
& "$engine\.venv\Scripts\python.exe" -m unittest discover
Push-Location $engine
$env:PYO3_PYTHON = (Resolve-Path '.venv\Scripts\python.exe').Path
$env:Path = "$(& $env:PYO3_PYTHON -c 'import sys;print(sys.base_prefix)');$env:Path"
cargo test --locked --test goal
cargo test --locked --test obs_v4 projected_payout
Pop-Location
```

## 开始一轮训练

```powershell
.\run_blue_gold_v1.ps1 -RewardMode ante -Amp fp16 -TotalSteps 5000000 -RunDir runs/ante-5m
.\eval_blue_gold_v1.ps1 -Checkpoint runs/ante-5m/checkpoints/final_model.pt -Panel TST -N 1000 -OutCsv runs/ante-5m/tst.csv
```

相对运行目录以 `engine-py` 为基准。每轮保存 `profile.json`、`config.json`、`progress.csv`、`resources.csv`、评估和模型。训练中断后用 `checkpoints/latest.pt` 续跑。不同奖励、精度和实验请分开目录。

[实验设计与复现步骤](BLUE_GOLD_V1.md) 包括从同一权重出发的速度对比、奖励对比和评估方法。

[2026 年 12 月 17 日实验结果](RESULTS_2026-12-17.md) 汇总 501 万步的奖励对照、独立评估、行为统计和本机速度。

## 本地复盘

双击 `local_report.cmd` 可查看 `runs` 下最近一次有结果的跳盲实验。脚本用 Python 标准库统计并更新该次实验的 `report.md`。若已测试首个小盲的标签决策表，会先核对结果并显示该项对照。默认不加载模型、不联网、不启动训练。

[经济规则与跳盲研究](SKIP_ECONOMY.md) 包括开局对照、独立复测、进度奖励和可选的本地千问复查步骤。

[跳盲短训与标签决策表](SKIP_PILOT.md) 记录三组短训和独立的 2,048 对开局验证，附离线训练及评估命令。只有标签决策表改善了该次测试的早期进度，尚未出现通关。

[本机与云端成本估算](GPU_COST.md) 列出本机耗时、Google Cloud 按时价和同等任务的换算方法。
