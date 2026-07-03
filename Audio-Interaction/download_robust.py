"""Robust model download script with retry logic."""
from huggingface_hub import snapshot_download, hf_hub_download
import os
import time
import sys

repo_id = "zhifeixie/AudioInteraction"
local_dir = "./checkpoints/"

# Files expected in the repo
expected_files = [
    "model.safetensors.index.json",
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
    "config.json",
    "generation_config.json",
    "model_config.yaml",
    "hyperparameters.yaml",
    "tokenizer.json",
    "tokenizer_config.json",
    "MiniOmni3_ChunkwisedEncoder.pth",
]

def download_with_retry(max_retries=5, retry_delay=30):
    """Download model with retry logic."""
    os.makedirs(local_dir, exist_ok=True)

    for attempt in range(1, max_retries + 1):
        print(f"\n=== Download attempt {attempt}/{max_retries} ===")
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                local_dir=local_dir,
                local_dir_use_symlinks=False,
                resume_download=True,
            )
            print(f"\n✓ Download completed successfully!")
            return True
        except Exception as e:
            print(f"✗ Attempt {attempt} failed: {str(e)[:200]}")
            if attempt < max_retries:
                print(f"  Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                print(f"\n✗ All {max_retries} attempts failed.")
                return False

def verify_download():
    """Verify downloaded files."""
    print("\n=== Verifying downloaded files ===")
    found_files = []
    missing_files = []

    for f in expected_files:
        filepath = os.path.join(local_dir, f)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            size_mb = size / (1024 * 1024)
            found_files.append(f"  ✓ {f} ({size_mb:.1f} MB)")
        else:
            missing_files.append(f"  ✗ {f}")

    # Also check for qwen25OmniConfig directory
    qwen_dir = os.path.join(local_dir, "qwen25OmniConfig")
    if os.path.isdir(qwen_dir):
        qwen_files = os.listdir(qwen_dir)
        found_files.append(f"  ✓ qwen25OmniConfig/ ({len(qwen_files)} files)")
    else:
        missing_files.append("  ✗ qwen25OmniConfig/")

    print("Found files:")
    for f in found_files:
        print(f)

    if missing_files:
        print("\nMissing files:")
        for f in missing_files:
            print(f)

    return len(missing_files) == 0

if __name__ == "__main__":
    success = download_with_retry(max_retries=5, retry_delay=30)
    if success:
        verify_download()
    else:
        print("\nDownload failed. Please check your network connection.")
        sys.exit(1)
