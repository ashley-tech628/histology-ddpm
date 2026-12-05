# 在 DataHub 上运行

题目没有给出 DataHub 的网址。下面适用于多数学校的 JupyterLab/DataHub；具体 GPU 服务器选项以你学校界面为准。

1. 登录学校的 DataHub，选择带 GPU 的 PyTorch/JupyterLab 环境（如果有），打开 **Terminal**。
2. 仓库已设为私有；先在 Terminal 登录你自己的 GitHub，再克隆：

```bash
gh auth login --hostname github.com --web
gh repo clone ashley-tech628/histology-ddpm
cd histology-ddpm
python -m pip install --user -r requirements.txt
python -c "import torch, torchvision, ignite; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python download_data.py
```

如果 DataHub 没有 `gh` 命令，可在 GitHub 网页登录后下载该私有仓库 ZIP，再通过 JupyterLab 上传并解压。如果最后一条输出 `False`，说明当前会话没有可用 GPU，先检查 DataHub 的启动选项。下载脚本只使用题目中的 `rushilprajapati/data-final`；整个数据集约 2.5 GB，但训练程序只读取其中的 `Histopathology` 类。若文件夹名称不同，请运行 `find data -maxdepth 3 -type d` 查看并以 `--data` 指向该类图片目录。若 Kaggle 提示要登录，请在 DataHub 的 Python 单元运行 `import kagglehub; kagglehub.login()`，按界面完成认证。不要把 token 写进代码或上传 GitHub。

3. 正式训练、绘图、采样和评估：

```bash
python train.py --data data --out runs/histology --epochs 50 --batch-size 16
python plot_losses.py
python sample.py --count 512 --batch-size 16
python evaluate.py --count 512
```

如果显存不足，把训练和采样的 `--batch-size` 改成 8。训练中断后，在原训练命令后增加 `--resume runs/histology/last.pt`；`--epochs` 是最终总轮数。

4. 上述命令复现基线配置；报告中的 EMA 结果还需要按 [IMPROVE_ZH.md](IMPROVE_ZH.md) 续训并以 100 步重新采样、评估。仓库的 `report/` 已包含由 Kaggle 实验生成的最终报告、图表和指标。若只想编译现成报告，在 Terminal 运行：

```bash
cd report
pdflatex report.tex
pdflatex report.tex
```

检查 PDF 是否为三页：前两页正文，第三页参考文献。如果 DataHub 没有 `pdflatex`，可把 `report/` 导入 Overleaf，或用本机 LaTeX 编译。重新训练的指标不一定与仓库中已记录的结果完全一致；不要把测试运行的分数当成正式实验结果。
