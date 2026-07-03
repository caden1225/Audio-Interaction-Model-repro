#!/bin/bash
# Audio-Interaction 环境安装脚本

set -e

echo "=============================================="
echo "Audio-Interaction Environment Setup"
echo "=============================================="

# 检查Python版本
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
echo "Python version: $PYTHON_VERSION"

# 克隆仓库
if [ ! -d "Audio-Interaction" ]; then
    echo "Cloning Audio-Interaction repository..."
    git clone https://github.com/xzf-thu/Audio-Interaction.git
fi

cd Audio-Interaction
export PYTHONPATH=./:$PYTHONPATH

# 安装基础依赖
echo ""
echo "Installing dependencies..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 || \
pip install torch torchvision torchaudio

# 安装其他依赖
pip install PyQt6 sounddevice flask_socketio flask pydub librosa openai-whisper

# 安装ML核心依赖（逐个安装避免超时）
echo "Installing ML packages..."
pip install safetensors
pip install tokenizers==0.23.0rc0
pip install huggingface_hub==0.34.1
pip install transformers==4.57.6
pip install lightning_utilities
pip install lightning
pip install litgpt==0.5.8

# 验证安装
echo ""
echo "Verifying installation..."
python -c "
import torch
import transformers
import lightning
print(f'PyTorch: {torch.__version__}')
print(f'Transformers: {transformers.__version__}')
print(f'Lightning: {lightning.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print('All packages installed successfully!')
"

echo ""
echo "=============================================="
echo "Environment setup complete!"
echo "Next: python download_model.py"
echo "=============================================="
