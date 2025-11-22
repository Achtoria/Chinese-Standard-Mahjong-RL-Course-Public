### Environment Setup

请在命令行依次执行以下命令进行环境安装（请自行安装 conda 和 cuda 驱动）：

```bash
conda create -n chinese_standard_mahjong python=3.12
conda activate chinese_standard_mahjong
pip install -r requirements.txt
```

### Supervised Learning

目前的模型，训练了 Botzone 上 Chinese-Standard-Mahjong 上六个月的对局数据（[下载地址](https://botzone.org.cn/downloadmatches) 请按照 botzone 提供格式的数据集，保存在 `supervised/data/` 目录下）。

在主目录下（即本文件所在的目录）：

对数据进行预处理，得到可以直接训练的数据（保存在 `supervised/dataset/` 目录下）：

```bash
python -m supervised.preprocess
```

模仿学习监督训练：

```bash
python -m supervised.supervised
```

训练结束后，参数保存在 `checkpoints/` 目录下。

### Reinforcement Learning Fine-tuning

模型参数将从上述监督学习得到的参数开始训练，以这组参数作为 baseline evaluate。

如果你需要修改模型起始的参数，可以参考 `a2c_ppo_acktr/arguments.py` 中的参数解析函数进行修改，其余的一些参数也可以参照进行修改。

主目录下包含了两种 RL 微调的方式：一种是每轮游戏固定三个对手为上述 baseline，一个作为当前 agent 进行强化学习（`main.py`）；另一种是四个 player 均是当前 agent，进行自博弈（`main_selfplay.py`）。

以 `main.py` 为例，只需执行以下命令即可开始训练：

```bash
python main.py
```

最终的模型参数、测试结果曲线将保存在 `trained_models/` 目录下。

### Evaluation

得到了若干参数后，为了选取一个最佳参数，考虑进行 $2000$ 次模拟赛，每次模拟随机挑出 $4$ 个模型参数，使用多线程进行 $60$ 个 episode。最终将每个模型参数按照平均 reward 从大至小输出。

按照如下命令开始 evaluation（对 `trained_models/` 目录下的模型进行）：

```bash
python evaluation.py
```

### Botzone 

在 `botzone/` 文件夹下，提供了直接可以上传 botzone 的 bot 代码压缩包：`botzone.zip`。

### Acknowledgements

本项目基于 [pytorch-a2c-ppo-acktr-gai](https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail) 的 PPO 框架开发。

