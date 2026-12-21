# 【已读 2026-12-20 · 知夏】2026-12-20 本地 v5 掩码修复及留出诊断

## 固定版本与数据边界

主库基线 `d682b88b7fd82edd1874cbf1c12ae841879dcac5` 加本次未提交改动。Forkei 固定 `227a83b75a53a277c4aeac2636b6c3f3a01fe823` 加 [blue-gold.patch](patches/blue-gold.patch)，补丁 SHA-256 为 `54888b44d233ead5465f673ed76ec2a262b2e3207fc56e466ff8ee94e17286d7`。下文 E 指 `../work/Forkei-BalatroAI/engine-py`。

历史训练目录为 `E/runs/bg-local-1220-quiet`。12 月 20 日 09:22:03（UTC+8）`supervisor.json` 与 `exit.json` 均为 deadline，晚于 09:21:20 的 training 心跳。`train.log` 确认停止在完整更新后，没有夜评或额外末次保存。保留 STOP 和 6 份整点检查点。三份 CSV 各 136 行对齐，主局 278,528 步，20,273 局结束，184,366 次非移动、88,330 次手牌交换、41 次小丑移动、5,791 次 Reach。手牌和小丑立即撤回分别 1,300 和 17 次。分支 443 次尝试、383 次可用、3,136 个世界步。计划内 12 份冻结源码摘要一致。上述训练早于修复，ep_win、ep_trunc 是滚动指标，eval.csv 仅表头。

本次使用其 `checkpoints/latest.pt`，SHA-256 为 `0863e0db2abd56b9dcec426830a12c03b73a7e5b0e35cdfda41d6d9c698a7a56`。仅通过 `evalkit.load_policy` 在 CPU 按 weights_only 和原 ABI 审查加载，不恢复优化器，不写回。开局编号只送入环境重置。观测遮挡逻辑未改，未做全量信息隔离复验。

## 复现与修复

- P0 在两张手牌的超大塔罗包使用倒吊人，余牌均需目标、原版禁止跳包。旧单局返回 truncated，数组接口返回完成 1 局。修复后 `src/core.rs` 的 `require_live_mask` 在预检及非终局、未达上限的执行后检查掩码，报出阶段、步数和上限。批量调用保留路号。没有自动跳包、补牌、补出牌或重新开局。真正终局与总步数上限仍正常处理。
- `src/vecenv.rs` 沿用各活跃路先预检、出错路刷新真实掩码并写中性输出的路径。`python/evalkit.py` 在送入环境前区分活跃空掩码和已结束的保持路。`python/train_v3.py:1150–1176` 在 step_arrays 出错时抛出异常，只有成功后才更新 EpisodeStats 和 MoveStats。执行后错误不承诺整批回滚。未对 GPU 训练实进程做故障注入。
- P1 原测试局面中已发手牌但动作 16 缺失。改用底层 `can_rearrange_hand()`，两张以上且有预算时才允许交换。包内同步 X5 预算，不增加 Reach、出牌或弃牌。回归覆盖塔罗与幻灵包、未发牌、星球包、空手和单牌、同槽和越界、必选牌随实体移动、预算耗尽及死神原有行为。
- 扩展新增 `STRICT_ACTION_MASKS=True`，策略导入时检查，防止旧扩展静默继续。权重格式、POLICY_ONLY_ABI=1 不变。原机 .venv 中扩展未覆盖，直接使用该旧扩展会被拒绝。

## 本次实测

以 [local_mask_probe.py](local_mask_probe.py) 调用 `evalkit.run_panel`。CPU 单线程、FP32、蓝牌金注、全解锁、贪心、公开即时估分开启、历史开启、无搜索、无训练、无脚本改选。每局最多 128 步，8 路单批，诊断总预算 60 秒，在决策边界检查。推理计时含环境公开预览，不单列估分耗时，未比较开关。选用独立于本轮训练和已知旧配对面板的 TST96000–TST96007，本次之后仅作诊断。

| 指标 | 本次结果 |
|---|---:|
| 样本、清盲、通关、截断 | 8、0、0、0 |
| 决策、非法动作、回退 | 89、0、0 |
| 选盲、跳盲、出牌、弃牌 | 8、16、40、16 |
| 卖小丑、卖消耗牌、选包内牌 | 1、4、4 |
| 手牌交换、小丑移动、Reach、立即撤回 | 均为 0 |
| 小丑可移动决策数 | 0 |
| 主面板墙钟、含固定局面及加载的诊断耗时 | 0.721 秒、1.234 秒 |
| 推理行数 | 收拢前后均 120 行，15 次前向 |

8 局都在底注 1 结束。没有发生移动，无法估计无效摆位率；脚本只检查交换前后公开手牌是否相同及立即撤回，不能据此判定策略价值。8 路未超过收拢最低宽度，本次不提供吞吐加速证据。

另以固定合成开局 880 为四个局面设置相同明牌手牌。仅布置首盲，之后允许策略自行移动，在首个非移动决定处停下。蓝图在普通小丑左右各一次，头脑风暴在普通小丑左右各一次。四局均确认允许移动小丑，四次都先选弃牌，无交换、无循环，未执行弃牌。未证明会纠正失效摆位，也不能据此排除后续循环。[知识清单](KNOWLEDGE.md)保持未掌握。

## 复核命令与退出码

PowerShell 7，从 BalatroAI 开始。实测使用 Python 3.12、PyTorch 本机环境、Rust 1.100.1。以下为本机隔离入口，先确认没有其他构建或训练占用。无需改写原 .venv、检查点或原始日志。

```powershell
$e=(Resolve-Path ../work/Forkei-BalatroAI/engine-py).Path
$py="$e/target/accept-1220-strict/Scripts/python.exe"
$env:PYTHONPATH="$e/python"
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:RAYON_NUM_THREADS='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:PYTHONUTF8='1'
& $py -B -s local_mask_probe.py
& $py -B -s -m pytest -q -s -p no:cacheprovider test_independent_start.py test_local_night.py test_held_inputs.py test_order_guard.py "$e/python/tests/test_manual_order.py" "$e/python/tests/test_policy_control.py"
& $py -B -s -m pytest -q -s -p no:cacheprovider test_branch_budget.py test_family_pilot.py test_knowledge_checklist.py test_self_branch.py -k 'not isolated_movements and not second_draw and not observation_mode and not expensive_first'
& $py -B -s policy_audit.py --scan .
& $py -B -s policy_audit.py --scan "$e/src"
& $py -B -s knowledge_checklist.py --check
```

上述命令均退出 0。第一组 74 项、42 个子测试通过，含独立生成训练代码后 8 次 CPU 决策，第二组 22 项通过、4 项未选。共 7 条 PyTorch nested tensor 警告。主库、Rust src、单独复制的 36 个引擎 Python 顶层源文件扫描通过。额外的 `policy_audit.py --scan "$e/python"` 退出 1，唯一命中为 `tests/test_manual_order.py:88` 在 pytest.raises(ValueError) 中故意传入自动排序参数的拒绝用例，该用例通过，未豁免扫描。知识清单 827 行一致。

```powershell
Push-Location $e
$env:PYO3_PYTHON=(Resolve-Path .venv/Scripts/python.exe).Path
$env:Path="$(& $env:PYO3_PYTHON -I -B -c 'import sys;print(sys.base_prefix)');$env:Path"
$env:CARGO_PROFILE_DEV_CODEGEN_UNITS='1'
cargo test --offline --locked -j 1 --test hand_size_zero --test manual_order --test card_order_env_pack -- --test-threads=1 --skip fuzz_around
cargo build --lib --offline --locked -j 1
Pop-Location
```

修复前另加 `--no-fail-fast`，退出 1，3 个新增回归失败。修复后退出 0，11 项通过，跳过 1 项 1,500 场随机测试。构建退出 0。本机隔离解释器由原 Python 的 `-I -B -m venv --without-pip target/accept-1220-strict` 创建，在新环境的 Lib/site-packages 下以 dependencies.pth 引用原依赖目录，并放置本次 target/debug/balatro_env.dll 的副本 balatro_env.pyd。该目录为可清理的本地构建产物，不随补丁分发。源码变更后需要重新构建，首次安装见 README。

补丁通过独立临时 Git 索引从固定上游执行正向 `git apply --cached --check`、实际正向应用与树比对、反向应用还原基线树，并在现有 Forkei 目录执行 `git apply --reverse --check`，均退出 0。113 个文件，正向树 `88884dd2589525bc3ae24bea0a8516cb61996c99`。旧补丁自带一处说明文字尾空格警告，未修改无关内容。真实索引未暂存改动。
