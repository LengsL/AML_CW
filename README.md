# COMP4132 Coursework

[CIFAR-10 蒸馏实验](notebooks/cifar10_distillation.ipynb)包含教师准备、学生训练、置换诊断和正式评估。以同一个 kernel 从头运行。教师 logits、索引、训练记录和学生模型状态在本次会话中传递。保存执行后的 Notebook 可以保留指标、校验结果和图表。重启 kernel 后需要重新运行训练。

## 运行

在项目目录打开 PowerShell。已有配好的 `py3` 可以直接启动。

```powershell
conda activate py3
python -m jupyter notebook notebooks/cifar10_distillation.ipynb
```

新环境使用 Python 3.11 和匹配的 PyTorch / torchvision，再运行 `python -m pip install --no-build-isolation -r requirement.txt`。选用 `py3` 的 Python kernel。配置单元支持以下模式。

| 模式 | 数据及用途 |
| --- | --- |
| `smoke` | 默认。离线合成数据、未训练教师、八个短学生训练路径 |
| `checkpoint-smoke` | CIFAR-10 训练子集、预训练教师、小规模学生训练 |
| `full` | 完整教师准备、32 次调参、18 次主实验和 6 次诊断 |

首次使用真实数据时需要下载 CIFAR-10 和权重。默认缓存在用户目录的 `.cache/comp4132`，可用环境变量 `AML_CACHE_DIR` 指定现有缓存。正式运行使用 CUDA（可用时）或 CPU。

定稿后，在 `full` 模式开启 `FINAL_TEST`。Notebook 完成并检查 56 次训练后读取测试数据，直接显示测试表和图。需要在演讲中使用 PNG 时，将 `EXPORT_FIGURES` 设为 `True`，图会保存到项目的 `figures/`。可选的 `RUN_CPU_REPLAY` 在正式测试后复跑一对学生实验。
