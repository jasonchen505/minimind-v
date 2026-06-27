# MiniMind-V 完整复现Plan

> 基于8卡RTX 3090 (24GB × 8) 算力资源制定
> 目标：完整复现MiniMind-V项目的全流程训练与评估

---

## 目录

1. [算力评估与资源规划](#一算力评估与资源规划)
2. [环境准备](#二环境准备)
3. [数据准备](#三数据准备)
4. [完整复现流程](#四完整复现流程)
5. [各阶段详细命令](#五各阶段详细命令)
6. [监控与调试](#六监控与调试)
7. [预期时间与成本](#七预期时间与成本)
8. [问题排查手册](#八问题排查手册)

---

## 一、算力评估与资源规划

### 1.1 硬件资源

| 资源 | 规格 | 说明 |
|------|------|------|
| GPU | RTX 3090 × 8 | 每卡24GB显存 |
| 总显存 | 192GB | 8卡并行 |
| 单卡算力 | ~35.6 TFLOPS (FP32) | BF16约翻倍 |
| 互联 | NVLink/PCIe | 取决于主板配置 |

### 1.2 模型参数与显存估算

| 组件 | 参数量 | 显存占用 (BF16) | 说明 |
|------|--------|-----------------|------|
| Vision Encoder (SigLIP2) | ~95M | ~190MB | 冻结，仅前向 |
| LLM Backbone | ~64M | ~128MB | 部分可训 |
| Projector | ~1M | ~2MB | 可训 |
| 优化器状态 | - | ~400MB | AdamW |
| 梯度 | - | ~130MB | 可训参数 |
| 激活值 | - | ~2-4GB | 取决于batch_size |
| **总计** | ~160M | **~3-5GB/卡** | 远小于24GB |

### 1.3 多卡策略选择

```
推荐策略：DDP (DistributedDataParallel)
原因：
1. 模型很小（65M LLM + 1M Proj），单卡完全放得下
2. DDP实现简单，项目原生支持
3. 主要目的是加速训练，不是分担显存

备选策略：不使用DeepSpeed
原因：
1. 模型太小，DeepSpeed的通信开销可能大于收益
2. 项目代码没有DeepSpeed支持
3. DDP已经足够快
```

### 1.4 Batch Size规划

| 阶段 | 单卡Batch Size | 8卡有效Batch Size | 梯度累积 | 等效Batch |
|------|---------------|-------------------|----------|-----------|
| Pretrain | 16 | 128 | 1 | 128 |
| SFT | 4 | 32 | 1 | 32 |

**说明**：
- Pretrain的max_seq_len=450，可以开更大的batch
- SFT的max_seq_len=768，需要减小batch
- 8卡DDP自动聚合梯度，等效batch_size = 单卡batch × 8

---

## 二、环境准备

### 2.1 基础环境

```bash
# 检查CUDA版本
nvidia-smi
nvcc --version

# 推荐配置
CUDA == 12.x
Python == 3.10
PyTorch >= 2.0 (支持BF16)
```

### 2.2 安装依赖

```bash
# 克隆项目
cd /home/chenyizhou
git clone --depth 1 https://github.com/jingyaogong/minimind-v
cd minimind-v

# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 验证PyTorch CUDA可用
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
# 应输出: True, 8
```

### 2.3 下载模型资源

```bash
# 方法1：使用modelscope（推荐国内）
pip install modelscope

# 下载SigLIP2视觉编码器
modelscope download --model gongjy/siglip2-base-p32-256-ve --local_dir ./model/siglip2-base-p32-256-ve

# 下载MiniMind LLM基座权重
modelscope download --model gongjy/minimind-3v-pytorch llm_768.pth --local_dir ./out

# 方法2：使用HuggingFace（需要网络）
# git clone https://huggingface.co/jingyaogong/siglip2-base-p32-256-ve ./model/siglip2-base-p32-256-ve
# wget https://huggingface.co/jingyaogong/minimind-3v-pytorch/resolve/main/llm_768.pth -P ./out
```

### 2.4 验证目录结构

```bash
# 确认结构正确
tree -L 2 .
# 应包含：
# minimind-v/
# ├── model/
# │   ├── siglip2-base-p32-256-ve/
# │   └── llm_768.pth (在out目录)
# ├── out/
# │   └── llm_768.pth
# ├── dataset/
# └── trainer/
```

---

## 三、数据准备

### 3.1 数据集概览

| 数据集 | 大小 | 条数 | 用途 |
|--------|------|------|------|
| pretrain_i2t.parquet | ~2GB | ~127万 | Pretrain阶段（可选） |
| sft_i2t.parquet | ~5GB | ~290万 | SFT阶段（必需） |

**注意**：SFT数据已包含Pretrain数据作为子集，可跳过Pretrain直接SFT。

### 3.2 下载数据

```bash
# 方法1：使用wget（推荐）
wget https://hf-mirror.com/datasets/jingyaogong/minimind-v_dataset/resolve/main/pretrain_i2t.parquet -P ./dataset
wget https://hf-mirror.com/datasets/jingyaogong/minimind-v_dataset/resolve/main/sft_i2t.parquet -P ./dataset

# 方法2：使用modelscope
# modelscope download --dataset gongjy/minimind-v_dataset --local_dir ./dataset

# 方法3：使用HuggingFace
# git clone https://huggingface.co/datasets/jingyaogong/minimind-v_dataset ./dataset
```

### 3.3 验证数据

```bash
# 可视化前5条数据
cd dataset
python lm_dataset.py

# 应生成：
# pretrain_i2t_preview.png
# sft_i2t_preview.png
```

---

## 四、完整复现流程

### 4.1 流程总览

```
┌─────────────────────────────────────────────────────────────┐
│                    MiniMind-V 复现流程                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Step 0: 环境准备 (30min)                                   │
│    ├── 安装依赖                                             │
│    ├── 下载模型资源                                         │
│    └── 下载数据集                                           │
│                                                             │
│  Step 1: 验证推理 (10min)                                   │
│    ├── 使用官方权重测试                                     │
│    └── 确认环境正确                                         │
│                                                             │
│  Step 2: Pretrain (可选, ~1h)                               │
│    ├── 8卡DDP训练Projector                                  │
│    └── freeze_llm=2, 仅训练Projector                        │
│                                                             │
│  Step 3: SFT (~30min)                                       │
│    ├── 8卡DDP训练Projector+首末层                           │
│    └── freeze_llm=1, 解冻首末层                             │
│                                                             │
│  Step 4: 评估测试 (10min)                                   │
│    ├── 命令行问答                                           │
│    └── 效果评估                                             │
│                                                             │
│  Step 5: (可选) WebUI部署                                   │
│    └── Gradio界面                                           │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 推荐复现路径

**快速路径（跳过Pretrain，约40分钟）**：
```
环境准备 → 下载数据 → 直接SFT → 评估
```

**完整路径（包含Pretrain，约2小时）**：
```
环境准备 → 下载数据 → Pretrain → SFT → 评估
```

**深度学习路径（多组实验，约1天）**：
```
环境准备 → 下载数据 → Pretrain → SFT → 消融实验 → 对比分析
```

---

## 五、各阶段详细命令

### 5.0 预检查

```bash
# 检查GPU状态
nvidia-smi

# 检查NCCL（DDP通信后端）
python -c "import torch.distributed as dist; dist.init_process_group('nccl'); print('NCCL OK'); dist.destroy_process_group()"

# 检查数据文件
ls -lh ./dataset/*.parquet
```

### 5.1 验证推理（使用官方权重）

```bash
# 下载官方训练好的权重
modelscope download --model gongjy/minimind-3v-pytorch --local_dir ./out

# 测试推理
python eval_vlm.py --load_from model --weight sft_vlm

# 预期输出：
# - 加载模型成功
# - 对6张测试图像生成描述
# - 显示生成速度
```

### 5.2 Pretrain阶段（可选）

```bash
# 单卡训练
python trainer/train_pretrain_vlm.py \
    --epochs 2 \
    --batch_size 16 \
    --learning_rate 4e-4 \
    --max_seq_len 450 \
    --freeze_llm 2 \
    --from_weight llm \
    --data_path ./dataset/pretrain_i2t.parquet \
    --use_wandb

# 8卡DDP训练（推荐）
torchrun --nproc_per_node 8 trainer/train_pretrain_vlm.py \
    --epochs 2 \
    --batch_size 16 \
    --learning_rate 4e-4 \
    --max_seq_len 450 \
    --freeze_llm 2 \
    --from_weight llm \
    --data_path ./dataset/pretrain_i2t.parquet \
    --use_wandb

# 参数说明：
# --epochs 2: 训练2轮
# --batch_size 16: 每卡batch size，8卡等效128
# --learning_rate 4e-4: Pretrain学习率（较高）
# --max_seq_len 450: 最大序列长度
# --freeze_llm 2: 仅训练Projector
# --from_weight llm: 基于LLM权重初始化
# --use_wandb: 启用训练日志
```

### 5.3 SFT阶段（必需）

```bash
# 单卡训练
python trainer/train_sft_vlm.py \
    --epochs 2 \
    --batch_size 4 \
    --learning_rate 5e-6 \
    --max_seq_len 768 \
    --freeze_llm 1 \
    --from_weight pretrain_vlm \
    --data_path ./dataset/sft_i2t.parquet \
    --use_wandb

# 8卡DDP训练（推荐）
torchrun --nproc_per_node 8 trainer/train_sft_vlm.py \
    --epochs 2 \
    --batch_size 4 \
    --learning_rate 5e-6 \
    --max_seq_len 768 \
    --freeze_llm 1 \
    --from_weight pretrain_vlm \
    --data_path ./dataset/sft_i2t.parquet \
    --use_wandb

# 如果跳过Pretrain，使用 --from_weight llm
torchrun --nproc_per_node 8 trainer/train_sft_vlm.py \
    --epochs 2 \
    --batch_size 4 \
    --learning_rate 5e-6 \
    --max_seq_len 768 \
    --freeze_llm 1 \
    --from_weight llm \
    --data_path ./dataset/sft_i2t.parquet \
    --use_wandb
```

### 5.4 评估测试

```bash
# 测试Pretrain模型
python eval_vlm.py --weight pretrain_vlm

# 测试SFT模型
python eval_vlm.py --weight sft_vlm

# 测试MoE模型（如果训练了）
python eval_vlm.py --weight sft_vlm --use_moe 1
```

### 5.5 WebUI部署（可选）

```bash
# 1. 转换为Transformers格式
python scripts/convert_vlm.py

# 2. 复制到scripts目录
cp -r minimind-3v ./scripts/minimind-3v

# 3. 启动WebUI
cd scripts && python web_demo_vlm.py
```

---

## 六、监控与调试

### 6.1 训练监控

```bash
# 查看GPU使用率
watch -n 1 nvidia-smi

# 查看训练日志
tail -f nohup.out

# 使用wandb/swanlab查看训练曲线
# 训练时添加 --use_wandb 参数
```

### 6.2 关键指标

| 指标 | 预期值 | 说明 |
|------|--------|------|
| Pretrain Loss | ~2.0 → ~1.5 | 下降趋势 |
| SFT Loss | ~3.0 → ~2.0 | 下降趋势 |
| GPU利用率 | >90% | 应接近满载 |
| 显存占用 | ~5-8GB/卡 | 远小于24GB |
| 训练速度 | ~100 samples/s | 8卡总计 |

### 6.3 断点续训

```bash
# 如果训练中断，使用相同命令添加 --from_resume 1
torchrun --nproc_per_node 8 trainer/train_sft_vlm.py \
    --epochs 4 \
    --from_resume 1 \
    # 其他参数保持不变
```

---

## 七、预期时间与成本

### 7.1 时间估算

| 阶段 | 单卡时间 | 8卡时间 | 说明 |
|------|----------|---------|------|
| 环境准备 | 30min | 30min | 一次性 |
| 数据下载 | 20min | 20min | 取决于网速 |
| Pretrain (2 epochs) | ~4h | ~30min | 可选 |
| SFT (2 epochs) | ~4h | ~30min | 必需 |
| 评估测试 | 10min | 10min | - |
| **总计（快速路径）** | - | **~1.5h** | 跳过Pretrain |
| **总计（完整路径）** | - | **~2h** | 包含Pretrain |

### 7.2 成本估算

```
云服务器成本（按3090约1.5元/小时/卡）：
- 8卡 × 2小时 × 1.5元 = 24元

本地服务器成本：
- 电费：约0.5元/小时 × 8卡 × 2小时 = 8元
- 硬件折旧：忽略不计

总计：约10-30元
```

---

## 八、问题排查手册

### 8.1 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| CUDA out of memory | batch_size太大 | 减小batch_size |
| NCCL错误 | 网络/驱动问题 | 检查NCCL，设置NCCL_DEBUG=INFO |
| Loss NaN | 学习率过大/数据问题 | 降低学习率，检查数据 |
| 训练速度慢 | 数据加载瓶颈 | 增加num_workers |
| 权重加载失败 | 路径错误 | 检查文件路径 |

### 8.2 调试命令

```bash
# 检查GPU状态
nvidia-smi

# 检查NCCL
export NCCL_DEBUG=INFO
torchrun --nproc_per_node 1 trainer/train_sft_vlm.py --epochs 0

# 检查数据
python -c "
import pyarrow.parquet as pq
pf = pq.ParquetFile('./dataset/sft_i2t.parquet')
print(f'行数: {pf.metadata.num_rows}')
print(f'列数: {pf.metadata.num_columns}')
"

# 检查模型
python -c "
from model.model_vlm import MiniMindVLM, VLMConfig
model = MiniMindVLM(VLMConfig())
total = sum(p.numel() for p in model.parameters()) / 1e6
print(f'总参数量: {total:.2f}M')
"
```

### 8.3 性能优化建议

```bash
# 1. 使用torch.compile加速（PyTorch 2.0+）
torchrun --nproc_per_node 8 trainer/train_sft_vlm.py --use_compile 1

# 2. 增加数据加载线程
torchrun --nproc_per_node 8 trainer/train_sft_vlm.py --num_workers 4

# 3. 使用pin_memory加速数据传输（默认已开启）

# 4. 调整batch_size充分利用显存
# 当前显存占用约5-8GB，可以尝试增大batch_size
torchrun --nproc_per_node 8 trainer/train_sft_vlm.py --batch_size 8
```

---

## 附录：快速命令汇总

```bash
# ============ 一键复现脚本 ============

# 1. 环境准备
pip install -r requirements.txt

# 2. 下载资源
modelscope download --model gongjy/siglip2-base-p32-256-ve --local_dir ./model/siglip2-base-p32-256-ve
modelscope download --model gongjy/minimind-3v-pytorch llm_768.pth --local_dir ./out
wget https://hf-mirror.com/datasets/jingyaogong/minimind-v_dataset/resolve/main/sft_i2t.parquet -P ./dataset

# 3. SFT训练（8卡）
torchrun --nproc_per_node 8 trainer/train_sft_vlm.py \
    --epochs 2 \
    --batch_size 4 \
    --learning_rate 5e-6 \
    --from_weight llm \
    --use_wandb

# 4. 评估
python eval_vlm.py --weight sft_vlm
```

---

> Plan制定完成，祝复现顺利！
