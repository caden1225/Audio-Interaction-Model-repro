#!/usr/bin/env python3
"""
Audio-Interaction 模型下载脚本
支持断点续传、多镜像源、进度显示
"""

import os
import sys
import time
import requests
from pathlib import Path

# ============ 配置 ============
REPO_ID = "zhifeixie/AudioInteraction"
HF_MIRROR = "https://hf-mirror.com"
HF_OFFICIAL = "https://huggingface.co"
DOWNLOAD_DIR = "./checkpoints"
CHUNK_SIZE = 1024 * 1024  # 1MB

# 文件清单: (文件名, 是否必需)
FILES = [
    # 配置文件 (小文件)
    ("model_config.yaml", True),
    ("config.json", True),
    ("hyperparameters.yaml", False),
    ("tokenizer.json", True),
    ("tokenizer_config.json", True),
    ("generation_config.json", False),
    ("model.safetensors.index.json", True),
    # 权重文件 (大文件)
    ("model-00001-of-00004.safetensors", True),
    ("model-00002-of-00004.safetensors", True),
    ("model-00003-of-00004.safetensors", True),
    ("model-00004-of-00004.safetensors", True),
    # 音频编码器
    ("audiointeraction_ChunkwisedEncoder.pth", True),
]

QWEN_CONFIG_FILES = [
    "config.json", "configuration.json", "tokenizer_config.json",
    "tokenizer.json", "vocab.json", "merges.txt", "spk_dict.pt",
    "preprocessor_config.json", "addition_tokens.json",
]

# ============ 下载函数 ============

def format_size(size):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"

def download_file(url: str, path: Path, timeout=60):
    """下载单个文件，支持断点续传"""
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # 检查是否已完整下载
    if path.exists():
        existing_size = path.stat().st_size
        try:
            head = requests.head(url, timeout=timeout)
            total = int(head.headers.get('content-length', 0))
            if existing_size == total and total > 0:
                print(f"  ⏭️  {path.name} already exists ({format_size(total)})")
                return True
        except:
            pass
    
    # 断点续传
    headers = {}
    resume_from = 0
    if path.exists():
        resume_from = path.stat().st_size
        headers['Range'] = f'bytes={resume_from}-'
        print(f"  🔄 {path.name} resuming from {format_size(resume_from)}")
    else:
        print(f"  📥 {path.name}")
    
    try:
        r = requests.get(url, headers=headers, timeout=timeout, stream=True)
        if r.status_code not in (200, 206):
            return False
        
        total = int(r.headers.get('content-length', 0)) + resume_from
        mode = 'ab' if resume_from > 0 else 'wb'
        downloaded = resume_from
        start_time = time.time()
        last_report = 0
        
        with open(path, mode) as f:
            for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        progress = downloaded / total * 100
                        if progress - last_report >= 20:
                            elapsed = time.time() - start_time
                            speed = downloaded / 1024 / 1024 / elapsed if elapsed > 0 else 0
                            print(f"     {path.name}: {progress:.0f}% ({format_size(downloaded)}/{format_size(total)}) @ {speed:.1f}MB/s")
                            last_report = progress
        
        elapsed = time.time() - start_time
        final_size = path.stat().st_size
        speed = final_size / 1024 / 1024 / elapsed if elapsed > 0 else 0
        print(f"  ✅ {path.name}: {format_size(final_size)} in {elapsed:.0f}s @ {speed:.1f}MB/s")
        return True
        
    except Exception as e:
        print(f"  ❌ {path.name}: {e}")
        return False

def download_with_fallback(filepath: str, download_dir: str, required: bool = True):
    """尝试多个镜像源下载"""
    path = Path(download_dir) / filepath
    
    # 尝试的URL列表
    urls = [
        f"{HF_MIRROR}/{REPO_ID}/resolve/main/{filepath}",
        f"{HF_OFFICIAL}/{REPO_ID}/resolve/main/{filepath}",
    ]
    
    for url in urls:
        if download_file(url, path):
            return True
    
    if required:
        print(f"  ⚠️  Failed to download required file: {filepath}")
    return False

# ============ 主程序 ============

def main():
    download_dir = sys.argv[1] if len(sys.argv) > 1 else DOWNLOAD_DIR
    download_dir = Path(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Audio-Interaction Model Downloader")
    print("=" * 60)
    print(f"Repository: {REPO_ID}")
    print(f"Target: {download_dir.absolute()}")
    print("")
    
    # 检查可用空间
    stat = os.statvfs(download_dir)
    free_space = stat.f_frsize * stat.f_bavail
    print(f"Available space: {format_size(free_space)} (required: ~13GB)")
    if free_space < 15 * 1024**3:
        print("⚠️  Warning: Low disk space!")
    print("")
    
    # 下载主文件
    print("--- Downloading model files ---")
    success_count = 0
    total_start = time.time()
    
    for filename, required in FILES:
        if download_with_fallback(filename, str(download_dir), required):
            success_count += 1
    
    # 下载 qwen25OmniConfig
    print("\n--- Downloading qwen25OmniConfig ---")
    config_dir = download_dir / "qwen25OmniConfig"
    config_dir.mkdir(exist_ok=True)
    
    for cf in QWEN_CONFIG_FILES:
        url1 = f"{HF_MIRROR}/{REPO_ID}/resolve/main/qwen25OmniConfig/{cf}"
        url2 = f"{HF_OFFICIAL}/{REPO_ID}/resolve/main/qwen25OmniConfig/{cf}"
        path = config_dir / cf
        
        if download_file(url1, path) or download_file(url2, path):
            success_count += 1
        else:
            print(f"  ⚠️  qwen25OmniConfig/{cf} not found (may be optional)")
    
    # 总结
    total_time = time.time() - total_start
    total_size = sum(f.stat().st_size for f in download_dir.rglob('*') if f.is_file())
    
    print("\n" + "=" * 60)
    print(f"Download Summary")
    print("=" * 60)
    print(f"Files downloaded: {success_count}")
    print(f"Total size: {format_size(total_size)}")
    print(f"Time: {total_time/60:.1f} minutes")
    print(f"Location: {download_dir.absolute()}")
    print("")
    
    # 验证关键文件
    required_files = [
        "model_config.yaml",
        "model.safetensors.index.json",
        "model-00001-of-00004.safetensors",
        "audiointeraction_ChunkwisedEncoder.pth",
    ]
    
    print("Verification:")
    all_ok = True
    for rf in required_files:
        path = download_dir / rf
        if path.exists() and path.stat().st_size > 1024**2:
            print(f"  ✅ {rf} ({format_size(path.stat().st_size)})")
        else:
            print(f"  ❌ {rf} missing or too small")
            all_ok = False
    
    if all_ok:
        print("\n✅ All required files ready! You can now run inference.")
        print(f"   python run_inference.py --checkpoint_dir {download_dir}")
    else:
        print("\n⚠️  Some required files are missing. Please retry download.")
        sys.exit(1)

if __name__ == "__main__":
    main()
