#!/usr/bin/env python3
"""
Audio-Interaction 推理脚本
支持离线推理和批量处理
"""

import os
import sys
import argparse
import torch
from pathlib import Path

# 添加项目路径
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from infer_online import run_inference


def parse_args():
    parser = argparse.ArgumentParser(
        description="Audio-Interaction Model Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 使用默认checkpoints目录
  python run_inference.py --audio_paths sample.wav

  # 指定checkpoint和音频
  python run_inference.py \\
      --checkpoint_dir ./checkpoints \\
      --audio_paths audio1.wav audio2.wav \\
      --max_new_tokens 512

  # CPU推理
  python run_inference.py --audio_paths sample.wav --device cpu

  # 自动选择最佳设备
  python run_inference.py --audio_paths sample.wav --device auto
        """
    )
    
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./checkpoints",
        help="模型权重目录 (default: ./checkpoints)"
    )
    parser.add_argument(
        "--audio_paths",
        nargs="+
        default=None,
        help="输入音频文件路径列表"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=4096,
        help="最大生成token数 (default: 4096)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="推理设备 (default: auto)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="随机种子 (default: 1337)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="采样温度，0=greedy (default: 0.0)"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.0,
        help="Top-p sampling，0=disabled (default: 0.0)"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="推理轮数 (default: 1)"
    )
    parser.add_argument(
        "--list_devices",
        action="store_true",
        help="列出可用设备并退出"
    )
    
    return parser.parse_args()


def get_best_device():
    """自动选择最佳可用设备"""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"🎮 CUDA available: {device_name}")
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("🍎 MPS available")
        return torch.device("mps")
    print("🖥️  Using CPU (will be slow)")
    return torch.device("cpu")


def resolve_device(device_str: str):
    """解析设备字符串"""
    if device_str == "auto":
        return get_best_device()
    return torch.device(device_str)


def verify_checkpoint(checkpoint_dir: str):
    """验证checkpoint目录结构"""
    ckpt = Path(checkpoint_dir)
    if not ckpt.exists():
        print(f"❌ Checkpoint directory not found: {ckpt.absolute()}")
        print(f"   Please download model first:")
        print(f"   python download_model.py {checkpoint_dir}")
        return False
    
    required = [
        "model_config.yaml",
        "model.safetensors.index.json",
        "tokenizer.json",
    ]
    
    missing = []
    for f in required:
        if not (ckpt / f).exists():
            missing.append(f)
    
    if missing:
        print(f"⚠️  Missing required files in {ckpt}:")
        for f in missing:
            print(f"   - {f}")
        return False
    
    # 统计文件大小
    total_size = sum(f.stat().st_size for f in ckpt.rglob('*') if f.is_file())
    print(f"✅ Checkpoint verified: {ckpt.absolute()}")
    print(f"   Total size: {total_size / 1024**3:.1f}GB")
    
    return True


def print_inference_config(args):
    """打印推理配置"""
    print("\n" + "=" * 60)
    print("Inference Configuration")
    print("=" * 60)
    print(f"Checkpoint:    {args.checkpoint_dir}")
    print(f"Audio files:   {args.audio_paths or 'Interactive mode'}")
    print(f"Max tokens:    {args.max_new_tokens}")
    print(f"Device:        {args.device}")
    print(f"Temperature:   {args.temperature}")
    print(f"Top-p:         {args.top_p}")
    print(f"Seed:          {args.seed}")
    print(f"Rounds:        {args.rounds}")
    print("=" * 60 + "\n")


def main():
    args = parse_args()
    
    # 列出设备
    if args.list_devices:
        print("Available devices:")
        print(f"  CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(f"    [{i}] {torch.cuda.get_device_name(i)}")
        print(f"  MPS:  {hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()}")
        print(f"  CPU:  True")
        return
    
    # 验证checkpoint
    if not verify_checkpoint(args.checkpoint_dir):
        sys.exit(1)
    
    # 解析设备
    device = resolve_device(args.device)
    
    # 打印配置
    print_inference_config(args)
    
    # 运行推理
    print("🚀 Starting inference...\n")
    try:
        result = run_inference(
            checkpoint_dir=args.checkpoint_dir,
            rounds=args.rounds,
            audio_paths=args.audio_paths,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            device=str(device),
        )
        
        print("\n" + "=" * 60)
        print("Inference Complete")
        print("=" * 60)
        if result:
            print(f"Result: {result}")
        
    except KeyboardInterrupt:
        print("\n⚠️ Inference interrupted by user")
    except Exception as e:
        print(f"\n❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
