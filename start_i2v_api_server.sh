#!/bin/bash

# Wan2.2 T2V API Server 启动脚本
# 使用8卡分布式推理

echo "Starting Wan2.2 I2V API Server with 8 GPUs..."

# 检查conda环境
if [[ "$CONDA_DEFAULT_ENV" != "wan" ]]; then
    echo "Warning: Current conda environment is not 'wan'. Please activate the wan environment first:"
    echo "conda activate wan"
    exit 1
fi

# 检查检查点目录
if [ ! -d "./Wan2.2-I2V-A14B" ]; then
    echo "Error: Checkpoint directory './Wan2.2-I2V-A14B' not found!"
    echo "Please make sure the model checkpoint is in the correct location."
    exit 1
fi

# 创建输出目录
mkdir -p outputs
mkdir -p logs

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=$PWD:$PYTHONPATH

# 启动API服务器 - 不生成日志文件，只在命令行显示
torchrun \
    --nproc_per_node=8 \
    --master_port=29500 \
    i2v_api_server.py

echo "I2V API Server stopped."
