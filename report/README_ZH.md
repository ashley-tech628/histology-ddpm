# Homework 3 LaTeX 报告

`report.tex` 是已经填写实验结果的 NeurIPS 格式报告，署名为 Xinying Liu。前两页为正文，第 3 页仅为参考文献。`figures/` 中的曲线与样本图来自 Kaggle 实验；`evidence/` 保存训练日志、配置和评估指标。`baseline_100_metrics.json` 的数值来自同一实验的 Notebook 输出，已在聊天记录中提供；其余证据文件来自 `hw3_results.zip`。

## 在 Overleaf 编译

上传包含以下文件的 ZIP，设置 `report.tex` 为 Main document，编译器选择 pdfLaTeX 或 XeLaTeX：

```
report.tex
neurips_2026.sty
figures/loss_curves.png
figures/ema_samples_grid.png
```

编译后确认 PDF 为三页，参考文献从第三页开始。报告使用的是 PyTorch-Ignite 默认 1000 维 logits FID，结果不应与常见 2048 维特征 FID 直接比较。
