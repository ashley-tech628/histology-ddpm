# Baseline 之后的 EMA 微调实验

现有 50 轮训练检查点 `runs/histology/last.pt` 可以继续训练到第 65 轮，并维护指数滑动平均（EMA）权重。脚本把结果写入独立的 `runs/histology_ema/`，不会覆盖原始 50 步和 100 步采样实验。验证损失每轮使用相同的随机噪声和时间步，便于观察趋势。

在已有 `project`、`data_root`、`run` 变量的 Kaggle Notebook 里，使用更新版源码中的 `finetune_ema.py`：

```python
run('finetune_ema.py', '--data', data_root,
    '--checkpoint', 'runs/histology/last.pt',
    '--out', 'runs/histology_ema',
    '--target-epoch', 65, '--batch-size', 16,
    '--learning-rate', 5e-5, '--ema-decay', 0.999)
```

脚本每轮保存 `ema.pt` 和可续训的 `last_training.pt`；中断后再次运行同一命令会自动续训到第 65 轮。

```python
run('sample.py', '--checkpoint', 'runs/histology_ema/ema.pt',
    '--out', 'runs/histology_ema/generated',
    '--count', 512, '--batch-size', 8, '--sample-steps', 100)
run('evaluate.py', '--data', data_root,
    '--generated', 'runs/histology_ema/generated',
    '--out', 'runs/histology_ema/metrics.json',
    '--count', 512, '--batch-size', 8)
```

将 EMA 模型的 `metrics.json` 与旧 100 步结果比较，优先看相同评估协议下的 FID 和样本图质量。EMA 不保证分数一定更好。如果没有改善，保留原始模型结果，并在报告中如实写明对比。
