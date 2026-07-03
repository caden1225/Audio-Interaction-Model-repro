# Audio-Interaction (AIM) 模型推理复现指南

## 项目信息
- **论文**: Audio Interaction Model (arXiv:2606.05121)
- **作者**: Zhifei Xie et al., NTU × NUS × CUHK
- **GitHub**: https://github.com/xzf-thu/Audio-Interaction
- **模型**: Audio-Interaction 3B (基于 Qwen2.5-Omni)

## 核心创新
Audio-Interaction 是首个统一的实时音频交互大模型，通过 "感知-决策-响应" 闭环实现：
- **持续监听**音频流，每400ms判断沉默还是响应
- **统一能力**: 离线音频理解、流式ASR、同声传译、语音对话、主动干预
- **3B参数**，基于Qwen2.5-Omni架构

## 硬件要求
| 配置 | 最低要求 | 推荐配置 |
|------|---------|---------|
| GPU | 8GB显存 (FP16) | 16GB+ (FP16/BF16) |
| CPU | 16GB内存 | 32GB+ |
| 存储 | 20GB可用空间 | 30GB+ |

## 环境准备

### 1. 克隆仓库
```bash
git clone https://github.com/xzf-thu/Audio-Interaction.git
cd Audio-Interaction
export PYTHONPATH=./:$PYTHONPATH
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

**requirements.txt 内容:**
```
PyQt6
sounddevice
flask_socketio
flask
pydub
librosa
openai-whisper
transformers==4.57.6
torch>=2.0
torchvision
torchaudio
litgpt==0.5.8
lightning
```

**注意**: 如果安装超时，可逐个安装或使用 `--no-deps` 选项：
```bash
pip install --no-deps transformers==4.57.6 huggingface_hub==0.34.1 \
    tokenizers==0.23.0rc0 safetensors lightning lightning_utilities litgpt==0.5.8
```

### 3. 下载模型权重

**方式A: 使用提供的下载脚本**
```bash
python download_model.py
```

**方式B: 使用 HuggingFace CLI**
```bash
huggingface-cli download zhifeixie/AudioInteraction \
    --local-dir ./checkpoints/ --resume-download
```

**方式C: 使用 Git LFS**
```bash
git lfs install
git clone https://huggingface.co/zhifeixie/AudioInteraction checkpoints
```

### 模型文件清单 (~13GB)
```
checkpoints/
├── model_config.yaml              # 模型配置 (795B)
├── config.json                    # 辅助配置 (683B)
├── hyperparameters.yaml           # 超参数 (554B)
├── tokenizer.json                 # Tokenizer (7MB)
├── tokenizer_config.json          # Tokenizer配置 (7KB)
├── model.safetensors.index.json   # 权重索引 (22KB)
├── model-00001-of-00004.safetensors  # 权重分片1 (2.8GB)
├── model-00002-of-00004.safetensors  # 权重分片2 (3.7GB)
├── model-00003-of-00004.safetensors  # 权重分片3 (3.7GB)
├── model-00004-of-00004.safetensors  # 权重分片4 (1.7GB)
├── audiointeraction_ChunkwisedEncoder.pth  # 音频编码器 (1.2GB)
└── qwen25OmniConfig/              # Qwen2.5-Omni配置
    ├── config.json
    ├── tokenizer.json
    ├── vocab.json
    ├── merges.txt
    └── ...
```

## 运行推理

### 离线推理 (推荐首次测试)
```bash
export PYTHONPATH=./:$PYTHONPATH
python run_inference.py \
    --checkpoint_dir ./checkpoints \
    --audio_paths assets/audio/sample_count.wav \
    --max_new_tokens 512 \
    --device cuda
```

### 在线流式推理
```bash
export PYTHONPATH=./:$PYTHONPATH
python infer_online.py
# 按提示输入音频路径进行交互式对话
```

### 批量推理
```bash
python run_inference.py \
    --checkpoint_dir ./checkpoints \
    --audio_paths assets/audio/sample_count.wav assets/audio/sample_translate.wav \
    --max_new_tokens 1024
```

## 推理参数说明

| 参数 | 默认值 | 说明 |
|------|-------|------|
| checkpoint_dir | ./checkpoints | 模型权重目录 |
| audio_paths | None | 输入音频文件路径列表 |
| max_new_tokens | 4096 | 最大生成token数 |
| temperature | 0.0 | 采样温度 (0=greedy) |
| top_p | 0.0 | nucleus sampling (0=disabled) |
| seed | 1337 | 随机种子 |
| device | cuda:0 | 运行设备 |

## 系统Prompt

模型使用以下内置系统提示：
```
You are a helpful assistant. When there is no user text, if the audio contains a question,
please answer it. If it is a sound effect, determine based on the sound whether help is needed.
```

## 测试音频样本

项目自带3个测试音频：
| 文件 | 内容描述 |
|------|---------|
| `assets/audio/sample_count.wav` | 数狗叫声（测试音频事件计数） |
| `assets/audio/sample_translate.wav` | 语音翻译测试 |
| `assets/audio/sample_music.wav` | 音乐+咳嗽（测试主动干预） |

## 常见问题

### Q1: 显存不足？
- 使用 `device=cpu` 在CPU上运行（较慢）
- 减小 `max_new_tokens`
- 使用量化版本（如果可用）

### Q2: tokenizers版本冲突？
```bash
pip install tokenizers==0.23.0rc0
```

### Q3: huggingface_hub版本冲突？
```bash
pip install huggingface_hub==0.34.1
```

### Q4: 下载速度慢？
- 使用镜像站: `export HF_ENDPOINT=https://hf-mirror.com`
- 或使用提供的 `download_model.py` 脚本（内置镜像加速）

## 复现验证清单

- [ ] 环境安装完成 (Python 3.9+, PyTorch 2.0+, transformers 4.57.6)
- [ ] 模型权重下载完整 (13GB, 11个文件+qwen25OmniConfig目录)
- [ ] 离线推理成功运行
- [ ] 输出结果合理（对音频问题的正确回答）
- [ ] 流式推理可交互运行

## 引用

```bibtex
@misc{xie2026audiointeractionmodel,
  title={Audio Interaction Model},
  author={Xie, Zhifei and Liu, Zihang and An, Ze and Hu, Xiaobin and Liao, Yue and Ma, Ziyang and Yang, Dongchao and Lin, Mingbao and Ye, Deheng and Yan, Shuicheng and Miao, Chunyan},
  year={2026},
  eprint={2606.05121},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2606.05121}
}
```

## License

本项目遵循 [Apache-2.0 License](https://github.com/xzf-thu/Audio-Interaction/blob/main/LICENSE)
