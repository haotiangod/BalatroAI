# BalatroAI · 蓝牌金注自对弈

目标是在固定蓝牌、金注和全解锁条件下，用模拟器自对弈训练能击败第 8 底注 Boss 的策略。评估先看通关率，同时报告到达的底注和清除的盲注数。训练不读取真人存档或操作记录。

本仓库保存训练入口、分析工具和对 [Forkei/BalatroAI](https://github.com/Forkei/BalatroAI) 的改动。上游版本固定为 `227a83b75a53a277c4aeac2636b6c3f3a01fe823`，对应许可见 [patches/LICENSE](patches/LICENSE)。原版游戏文件、模型和逐局记录均不随仓库分发。

## 当前训练原则

**不预设应该怎么做。** 主线只根据公开信息、原游戏合法动作和自对弈后果学习。允许提供可见规则、分数预览、可学习的价值估计和有预算的自采样比较。禁止用专家答案、指定打法、额外排序或非法动作回退替策略决定。真人建议和特定牌组可以用于构造诊断，不写入策略标签或奖励。

商店可以将合法的直接离店作为对照候选。先保留策略采样动作和另一个模型候选，第三位才考虑离店。已有离店就不重复，平分保留原动作。候选会占用探索预算，须与随机第三位同成本比较。目前只在离线商店对照中使用。主局仍由策略采样，禁止把离店当作异常兜底。

当前优先使用 [Walter 独立自训练](WALTER_NIGHT_2026-12-20.md)，通过 [walter_night.py](walter_night.py) 启动。Forkei 从零训练暂缓，其入口为 [night_train.py](night_train.py)，限步成对比较使用 [family_pilot.py](family_pilot.py)。[常驻约束](AGENTS.md)与[现行交接](HANDOVER.md)优先于所有历史记录。Forkei 新实验从零开始，Walter 保留冻结基座并单独学习。仅同一实验的合规最新检查点可以恢复。禁止从旧档案启动旧代码和权重。

若上游拒绝或未授权后续使用，独立路线按[从零训练自检](ORDER_AND_START_2026-12-20.md)准备。可单独运行 `& $py -B -m pytest -q -s test_independent_start.py`，无需 Walter 权重、推理实现或对局文件。

## 当前结果与任务

- [自主决策和评测记录](POLICY_ONLY_2026-12-20.md)列出两种公开掩码、计分辅助与搜索的区分、复核命令和算力预算。独立 Walter 在相同 384 局中分别有 44 和 213 局通关。独立训练已部署，暂不并入 Forkei。
- [知识清单](KNOWLEDGE.md)按项目列出引擎结算、输入、敏感性和策略掌握证据。[规则页](RULES.md)与[内容核验](CONTENT_2026-12-19.md)解释卡池和全解锁的边界。
- [摆位核验](JOKER_MOVE_AUDIT_2026-12-19.md)、[分支和外部资料复核](SELF_TRAINING_2026-12-19.md)、[旧配对数据](PAIRED_2026-12-19.md)仅作历史依据。后续跟踪拖动循环、非移动吞吐和同成本通关率。

## 文档阅读标签（标题打标）

**规则（2026-12-19 起，项目级）：** 交接、建议、分析、报告这类**一次性 md 文档**，被下一位 LLM 读过以后，直接把阅读状态写进一级标题，后来者看标题就知道读没读过，不必打开正文确认。

- **怎么打：** 只改原有一级标题 `# …`，在开头加状态前缀，不新增正文行。
- **格式：** `# 【已读 YYYY-MM-DD · 读者】原标题`；已过期再加 `· 过期`。
- **未带【已读】前缀 = 未读。** 下一棒优先读没有前缀的那一份。
- **读过即改标题。** 接手者动手之前，先把自己读的那份标题加上 `【已读 …】`，再干活。
- **带【已读】= 默认不再通读。** 只有出现新任务、要核对具体数字或对结论有疑问时，才按小标题定位到相关小节。
- **确需重读：** 在状态前缀里补 `↺YYYY-MM-DD`，不删旧标记。
- **常驻参考文档不打标**（`README.md`、`RULES.md` 这类索引和规则文件本来就是每棒都要查的）。
- **交接文档按「交接文档标签法」用文件名打标（本项目落地）：** 现行交接叫 `HANDOVER.md`，同一时间只允许一份；过期交接改名为 `STALE_<原名>`（如 `STALE_HANDOFF_2026-12-19.md`）；`STALE_` 前缀的、以及其他没标 `HANDOVER.md` 的旧交接一律禁读正文（不引用、不继承其结论），要历史就读原始证据（`RESULTS_*`、git log 等）。写新交接时先把旧的改名再写新的，不删旧文件。

## 准备环境

以下命令在 Windows PowerShell 7 下运行。开发机使用 Python 3.12、Rust MSVC、Visual Studio C++ 生成工具、uv 和支持 CUDA 的 NVIDIA 驱动。进入本仓库根目录后，在**首次安装**时执行以下步骤。已有可用环境时可直接运行验证命令。

```powershell
.\prepare_engine.ps1
Push-Location ..\work\Forkei-BalatroAI\engine-py
uv venv .venv --python 3.12
$env:VIRTUAL_ENV = (Resolve-Path .venv).Path
uv pip install --python .venv maturin==1.16.0 numpy==2.5.5 psutil==7.2.2 pytest
uv pip install --python .venv torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\maturin.exe develop --release --locked
Pop-Location
```

脚本把模拟器放在本仓库的同级目录 `work/Forkei-BalatroAI` 中。准备脚本会检查版本并尝试识别已经应用的补丁。修改 Rust 源码后需重新构建扩展。训练或评估时请使用同一个 Python 环境。

## 验证

```powershell
$engine = (Resolve-Path '..\work\Forkei-BalatroAI\engine-py').Path
$py = "$engine\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$engine\python"
$env:PYTHONUTF8 = '1'
& $py -B policy_audit.py --scan .
& $py -B -m pytest -q test_order_guard.py test_walter_eval.py tools/test_build_walter_eval.py "$engine/python/tests/test_manual_order.py" "$engine/python/tests/test_policy_control.py"
Push-Location $engine
$env:PYO3_PYTHON = $py
$env:Path = "$(& $py -c 'import sys;print(sys.base_prefix)');$env:Path"
cargo check --locked --tests -j 2
cargo test --locked -j 2 --test manual_order --test hidden_discards --test content_coverage --test consumable_coverage
Pop-Location
```

有本地探针报告、原版简中名称和测试日志时，可运行 `& $py -B knowledge_checklist.py --check` 复核清单。独立评估的依赖和命令见[公开掩码记录](POLICY_ONLY_2026-12-20.md)。

## 有限步数自训练验收

以下命令需要可用 CUDA 设备和新目录名。双方从零开始，四次更新。实验组计算分支，反馈权重为零，核对主动作和最终权重。前台共用模式保留两个物理核心，不开启夜间常驻任务。

```powershell
& $py -B family_pilot.py bg-family-policy-only-check --foreground --experiment observe --replicate 9 --micro 512 --updates 4
```

`run_blue_gold_v1.ps1` 与 `eval_blue_gold_v1.ps1` 用于独立基线。已有本地 `runs` 和 `output` 目录仅保留证据。过往实验文件中描述的旧干预参数、旧扩展和旧检查点不能复用。
