# Chinese Standard Mahjong AI

基于深度强化学习的国标麻将 AI 系统，采用类 [Mortal](https://github.com/Equim-chan/Mortal) 风格的 ResNet 架构，结合监督学习预训练与 PPO 自博弈强化学习进行训练。

## 项目特点

- **模型架构**：20 层 ResNet，使用 Mish 激活函数和 Channel Attention (SE) 模块
- **训练方式**：两阶段训练 —— 监督学习预训练 + PPO 自博弈强化学习微调
- **特征设计**：175 维观测特征 × 4 × 9 的张量表示（门风、圈风、手牌、副露、弃牌历史、未见牌等）
- **动作空间**：236 维离散动作（Pass、Hu、Play、Chi、Peng、Gang、AnGang、BuGang）
- **评估系统**：基于 Model Pool 和 ELO 评分的异步评估机制

## 环境配置

请在命令行依次执行以下命令进行环境安装（请自行安装 conda 和 CUDA 驱动）：

```bash
conda create -n chinese_standard_mahjong python=3.12
conda activate chinese_standard_mahjong
pip install -r requirements.txt
```

## 监督学习

使用 Botzone 平台的 IJCAI2025 Chinese-Standard-Mahjong 提供的对局数据进行模仿学习预训练。

### 数据准备

1. 从 [Botzone 下载页面](https://botzone.org.cn/static/gamecontest2025a.html) 下载对局数据
2. 将数据按照 Botzone 格式保存至 `supervised/data/` 目录

### 数据预处理

将原始对局数据转换为可训练的张量格式：

```bash
python -m supervised.preprocess
```

预处理后的数据将保存在 `supervised/dataset/` 目录下。

### 监督训练

```bash
python -m supervised.supervised
```

训练配置可在 `supervised/supervised.py` 中修改：

```python
GPU_IDS = [0, 1, 2, 3]  # 使用的 GPU 列表
BATCH_SIZE = 512        # 每个 GPU 的批次大小
EPOCHS_NUM = 20         # 训练轮数
```

训练过程使用 wandb 记录，模型参数保存在 `checkpoints/` 目录下。

## 强化学习微调

基于监督学习预训练的模型参数，使用 PPO 算法进行自博弈强化学习微调。

### 训练启动

```bash
python main_selfplay.py --ckpt-start-path <预训练模型路径>
```

### 主要训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num-processes` | 60 | 并行环境数量 |
| `--num-steps` | 100 | 每次采样的步数 |
| `--ppo-epoch` | 4 | PPO 迭代轮数 |
| `--num-mini-batch` | 16 | Mini-batch 数量 |
| `--backbone-lr` | 1e-4 | Backbone 学习率 |
| `--actor-lr` | 1e-4 | Actor Head 学习率 |
| `--critic-lr` | 1e-4 | Critic Head 学习率 |
| `--kl-coef` | 0.1 | KL 散度正则化系数 |
| `--entropy-coef` | 0.1 | 熵正则化系数 |
| `--clip-param` | 0.05 | PPO 裁剪参数 |
| `--gamma` | 1.0 | 折扣因子 |
| `--num-env-steps` | 1e8 | 总训练步数 |

### 多 GPU 训练

```bash
python main_selfplay.py --train-device-ids 0,1,2,3 --sample-device cuda:0 --eval-device cuda:0
```

### 训练输出

- 模型参数保存在 `results/ppo/<timestamp>/` 目录
- 训练曲线通过 wandb 实时记录（项目名：`Chinese-Standard-Mahjong`）

## 评估

训练过程中会自动进行异步评估，使用 Model Pool 机制维护历史模型，基于 ELO 评分系统评估模型性能。

评估参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--eval-interval` | 20000000 | 评估间隔（总步数） |
| `--eval-episodes` | 20000 | 评估对局数 |
| `--base-model-interval` | 100000000 | 模型池更新间隔 |

## 项目结构

```
Chinese_Standard_Mahjong/
├── src/
│   ├── model.py          # ResNet 模型定义（Policy + Value Head）
│   ├── env.py            # 国标麻将环境
│   ├── feature.py        # 特征工程（观测/动作编码）
│   ├── agent.py          # Agent 基类
│   ├── algo/
│   │   └── ppo.py        # PPO 算法（带 KL 正则化）
│   ├── storage.py        # Rollout 数据存储
│   ├── envs.py           # 向量化环境封装
│   ├── arguments.py      # 命令行参数
│   └── utils.py          # 工具函数
├── supervised/
│   ├── preprocess.py     # 数据预处理
│   ├── dataset.py        # PyTorch Dataset
│   └── supervised.py     # 监督学习训练脚本
├── botzone/              # Botzone 部署代码
├── evaluator.py          # 评估器（Model Pool + ELO）
├── main_selfplay.py      # 自博弈训练主程序
└── evaluate.py           # 独立评估脚本
```

## 技术细节

### 模型架构

- **Backbone**：20 层 ResBlock，每层 256 通道
- **激活函数**：Mish（`x * tanh(softplus(x))`）
- **注意力机制**：Channel Attention（平均池化 + 最大池化）
- **归一化**：LayerNorm
- **Policy Head**：全连接层（256×4×9 → 1024 → 236）
- **Value Head**：全连接层（256×4×9 → 512 → 1）

### PPO 改进

- **KL 散度约束**：使用预训练模型作为 Expert，防止策略漂移
- **自适应系数**：熵系数和 KL 系数根据目标值自动调整
- **温度衰减**：采样温度从 1.5 逐步衰减至 1.0
- **Cosine 学习率调度**：带 Warmup 的余弦退火

## License

MIT License

