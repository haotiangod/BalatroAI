# 蓝牌金注训练的本机与云端成本

截至 2026 年 12 月 17 日，建议留在本机完成当前阶段。短训已能在几分钟内筛查奖励和探索，标签决策表可用标准库从现有逐局记录拟合。云端没有实测结果。以下只作预算估算。

## 本机基准

[两轮 FP16 长测](RESULTS_2026-12-17.md)在 RTX 2060 6 GiB 上达到每秒 2,381 至 2,597 环境步，按此速度，1 亿步约 10.7 至 11.7 小时，另计评估。约四分之一的时间花在环境模拟，GPU 加速比不能直接换算为整轮提速。

[本次短训](SKIP_PILOT.md)将并行环境减至 64，微批量减至 512。三组预留显存峰值约 2.0 至 2.2 GiB，物理内存紧张仍会暂停训练。先检查可用内存与提交余量，避免同时在 GPU 加载其他模型。普通统计和标签表训练可单独使用 Python 标准库。

## 外部算力报价

[Google Cloud 加速型整机价目表](https://cloud.google.com/products/compute/pricing/accelerator-optimized?hl=en)的美国爱荷华区报价，单位为美元。各机型按相同的假设速度每秒 5,000 步演算，1 亿步等于 5.56 小时。最后两列为示例，未计启动、部署、等待、检查点恢复、存储、网络和税费。

| 实例 | GPU | vCPU / 内存 | 按需每小时 | Spot 每小时 | 按需示例 | Spot 示例 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| g4-standard-6 | 1/8 RTX PRO 6000，12 GB 显存 | 6 / 22 GiB | 0.646880 | 0.256500 | 3.59 | 1.43 |
| g2-standard-4 | 1 张 L4 | 4 / 16 GiB | 0.706832 | 0.423016 | 3.93 | 2.35 |
| g2-standard-8 | 1 张 L4 | 8 / 32 GiB | 0.853624 | 0.510832 | 4.74 | 2.84 |

- [G4 切分实例](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines)使用共享 GPU，当前[区域表](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones?hl=en)仅列出 `us-central1-b`，需[专用 vGPU 驱动](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu)。不能按完整 GPU 预估吞吐。G2 的两行配置不同，单凭价差无法推断同一机型近期降价。
- [Spot 实例](https://docs.cloud.google.com/compute/docs/instances/spot)会随供需调价，也可能被中断。预算应采用拟用区域的当日报价和包含恢复开销的有效步速。[Google Cloud 试用](https://docs.cloud.google.com/free/docs/free-cloud-features)对 GPU 有限制，不能假定试用账户即可开卡。
- [Colab 免费版](https://research.google.com/colaboratory/faq.html)的卡型和可用时长动态变化，单次最多 12 小时，适合临时验证。使用任何外部算力都要先解决训练代码和检查点的传输、保存与授权。

## 如何决定

先确定是要赶时间还是要减少花费。训练费约等于目标环境步数除以实测每秒环境步数，再除以 3,600，乘以整机小时费。将项目相同的配置和相同的评估频率用于比较。

- 若要求 4 小时完成 1 亿步，算上暂停和恢复后需要每秒至少 6,945 步。
- 以上述 Spot 单价为例，G4 切分实例只要达到 4 核 L4 有效步速的 60.64% 以上，单位步数的算力费就更低。若 4 核 L4 实测每秒 5,000 步，对应门槛约为 3,032 步。
- 8 核 L4 至少要比 4 核 L4 快约 20.8%，才能抵消较高的 Spot 单价。是否值得取决于 CPU 模拟和内存瓶颈。
- 本机比较电费时，用训练相对空闲的整机增量功率乘以时长和电价。单看显卡功率会漏掉 CPU 等设备。

已有相同硬件的日志时可用 `compare_training.py` 的 `--steps` 和 `--usd-per-hour` 参数估算。不要把云端小时费直接乘以本机训练时长。
