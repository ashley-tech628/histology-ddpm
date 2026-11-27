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
python train.py --data data --out runs/histology --epochs 50 --batch-size 32
python plot_losses.py
python sample.py --count 512 --batch-size 16
python evaluate.py --count 512
python report/make_results.py
```

如果显存不足，把训练和采样的 `--batch-size` 改成 8。训练中断后，在原训练命令后增加 `--resume runs/histology/last.pt`；`--epochs` 是最终总轮数。

4. 报告所需结果在 `runs/histology/`：`loss_curve.png`、`samples_grid.png`、`metrics.json`。报告源码是 `report/report.tex`，仓库已包含官方 NeurIPS 2026 样式文件。把作者名换成你的名字，然后在 Terminal 运行：

```bash
cd report
pdflatex report.tex
pdflatex report.tex
```

检查 PDF 是否恰好两页。如果 DataHub 没有 `pdflatex`，可把整个仓库导入 Overleaf，或用本机 LaTeX 编译。提交前需自己检查图像质量、数字、篇幅和课程要求。不要把测试运行的分数当成正式实验结果。
