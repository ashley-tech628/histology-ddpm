# 在 Kaggle Notebook 上跑 Homework 3

Kaggle 可以直接挂载题目指定的数据集，不需要在 Notebook 里下载 2.5 GB。按以下步骤操作：

1. 从本项目的交付文件下载 `histology-ddpm-source.zip`。在 Kaggle 的 **Datasets → New Dataset** 上传此 ZIP，保持 **Private**。Kaggle 会自动解压 ZIP。这个数据集只是代码；不要把训练输出或 GitHub 凭据放进去。
2. 打开题目指定的 [Scientific Image Classification Dataset](https://www.kaggle.com/datasets/rushilprajapati/data-final)，点 **Code → New Notebook**。此操作会把题目数据集挂载为 Notebook Input。
3. 在 Notebook 右侧 **Input → Add Input**，添加刚创建的私有代码数据集。在 **Session options** 选 **GPU**，并开启 **Internet**（用于安装依赖和下载 Inception 权重）。
4. 在 Notebook 中依次运行以下单元。第一单元会找出代码 ZIP 解压后的目录并复制到可写的 `/kaggle/working`。

```python
from pathlib import Path
import shutil, os, sys

inputs = Path('/kaggle/input')
print('Input folders:', [p.name for p in inputs.iterdir()])
source = next(p.parent for p in inputs.rglob('train.py') if p.parent.name == 'histology-ddpm')
project = Path('/kaggle/working/histology-ddpm')
shutil.copytree(source, project, dirs_exist_ok=True)
os.chdir(project)
sys.path.insert(0, str(project))
print('Code copied to:', project)
```

```python
%pip install -q -r /kaggle/working/histology-ddpm/requirements.txt
import torch, torchvision, ignite
print('GPU available:', torch.cuda.is_available())
print('PyTorch:', torch.__version__, 'Torchvision:', torchvision.__version__)
```

如果 GPU 显示 `False`，回到 Session options 检查 Accelerator。安装包后若导入失败，重启 Notebook session 再运行。

```python
from pathlib import Path
from ddpm.data import find_images

# Kaggle 的新旧 Notebook 布局可能分别使用 /kaggle/input/datasets/...
# 或 /kaggle/input/...；按类别文件夹名称发现题目图片。
class_folders = sorted(
    p for p in Path('/kaggle/input').rglob('*')
    if p.is_dir() and p.name.lower() == 'histopathology'
)
print('Histopathology folders:', class_folders)
assert class_folders, '没有找到 Histopathology 文件夹；检查题目数据集是否已经添加到 Input'
data_root = class_folders[0]
images = find_images(data_root)
print('Histopathology image count:', len(images))
print('First image:', images[0])
```

如果找到多个同名文件夹，请检查打印的路径并选择题目数据集下的那个。`find_images` 只会选择 Histopathology 类；若目录不明，它会报错而不会混用其他五类。

```python
import subprocess

def run(*args):
    subprocess.run(['python', *map(str, args)], cwd=project, check=True)

run('train.py', '--data', data_root, '--out', 'runs/histology',
    '--epochs', 50, '--batch-size', 16, '--workers', 2)
run('plot_losses.py')
run('sample.py', '--count', 512, '--batch-size', 8)
run('evaluate.py', '--data', data_root, '--count', 512, '--batch-size', 8)
```

若显存不足，把训练 `--batch-size` 改为 8、采样改为 4。训练中断时，在原 `train.py` 调用末尾加上 `--resume runs/histology/last.pt`，`--epochs` 保持最终目标轮数。Kaggle 的单次运行有时间限制；若无法在一次版本运行内完成，先保存/下载 `last.pt`，下次从该检查点继续。不要把 `--max-batches` 用于正式报告。

```python
from IPython.display import display, Image
import json

display(Image(filename='runs/histology/loss_curve.png'))
display(Image(filename='runs/histology/samples_grid.png'))
print(json.loads(Path('runs/histology/metrics.json').read_text()))
```

以上单元复现 50 轮基线。若要继续到报告中的 EMA 实验，按 [IMPROVE_ZH.md](IMPROVE_ZH.md) 使用 `finetune_ema.py`，并以 100 步 DDIM 重新采样和评估。基线结果保存在 `/kaggle/working/histology-ddpm/runs/histology/`；EMA 结果保存在 `runs/histology_ema/`。请下载检查点、损失 CSV、指标 JSON 和样本图，避免会话结束后丢失。已完成的报告源码、样式文件和图位于 `report/`；编译步骤见 [report/README_ZH.md](report/README_ZH.md)。报告正文两页，参考文献在第三页。
