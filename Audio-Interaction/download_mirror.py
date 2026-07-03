#!/usr/bin/env python3
"""Download AudioInteraction model from hf-mirror.com with resume support."""
import os
import requests
import time
from pathlib import Path

BASE_URL = "https://hf-mirror.com/zhifeixie/AudioInteraction/resolve/main"
LOCAL_DIR = "./checkpoints"
CHUNK_SIZE = 1024 * 1024  # 1MB chunks

# All files to download with their relative paths
FILES = [
    # Small files first
    ("config.json", 683),
    ("generation_config.json", 138),
    ("model_config.yaml", 795),
    ("hyperparameters.yaml", 554),
    ("tokenizer_config.json", 7230),
    ("model.safetensors.index.json", 21900),
    ("tokenizer.json", 7030000),
    # Large files
    ("audiointeraction_ChunkwisedEncoder.pth", 1374389535),  # ~1.28GB
    ("model-00001-of-00004.safetensors", 4232052736),  # ~3.94GB
    ("model-00002-of-00004.safetensors", 4208975872),  # ~3.92GB
    ("model-00003-of-00004.safetensors", 4208975872),  # ~3.92GB
    ("model-00004-of-00004.safetensors", 1943478272),  # ~1.81GB
]

# qwen25OmniConfig files
QWEN_CONFIG_FILES = [
    ".gitattributes",
    "LICENSE",
    "README.md",
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "spk_dict.pt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def download_file(rel_path, expected_size=None, max_retries=5):
    """Download a single file with resume support and retry logic."""
    url = f"{BASE_URL}/{rel_path}"
    local_path = os.path.join(LOCAL_DIR, rel_path)
    os.makedirs(os.path.dirname(local_path) if "/" in rel_path else LOCAL_DIR, exist_ok=True)

    # Check existing file
    existing_size = os.path.getsize(local_path) if os.path.exists(local_path) else 0
    if existing_size > 0 and expected_size and existing_size >= expected_size:
        print(f"  [SKIP] {rel_path} ({existing_size / 1024 / 1024:.1f} MB)")
        return True

    for attempt in range(1, max_retries + 1):
        try:
            headers = {}
            resume_from = 0
            if os.path.exists(local_path):
                resume_from = os.path.getsize(local_path)
                if resume_from > 0:
                    headers["Range"] = f"bytes={resume_from}-"

            r = requests.get(url, headers=headers, timeout=60, stream=True)

            if r.status_code == 200:
                mode = "wb"
                downloaded = 0
            elif r.status_code == 206:
                mode = "ab"
                downloaded = resume_from
                print(f"  [RESUME] {rel_path} from {resume_from / 1024 / 1024:.1f} MB")
            elif r.status_code == 416:  # Range not satisfiable - file already complete
                print(f"  [DONE] {rel_path}")
                return True
            else:
                print(f"  [ERROR] HTTP {r.status_code} for {rel_path}")
                if attempt < max_retries:
                    time.sleep(10)
                    continue
                return False

            total_size = int(r.headers.get("Content-Length", 0))
            if r.status_code == 206:
                total_size += downloaded

            with open(local_path, mode) as f:
                for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if expected_size and downloaded >= expected_size:
                            break

            final_size = os.path.getsize(local_path)
            print(f"  [OK] {rel_path} ({final_size / 1024 / 1024:.1f} MB)")
            return True

        except Exception as e:
            print(f"  [RETRY {attempt}/{max_retries}] {rel_path}: {str(e)[:80]}")
            if attempt < max_retries:
                time.sleep(10 * attempt)
            else:
                print(f"  [FAIL] {rel_path} after {max_retries} attempts")
                return False

    return False


def main():
    print("=" * 60)
    print("AudioInteraction Model Download")
    print(f"Source: {BASE_URL}")
    print(f"Target: {LOCAL_DIR}")
    print("=" * 60)

    os.makedirs(LOCAL_DIR, exist_ok=True)
    total_files = len(FILES) + len(QWEN_CONFIG_FILES)
    success_count = 0
    fail_count = 0

    # Download main files
    print("\n--- Downloading main files ---")
    for i, (rel_path, expected_size) in enumerate(FILES, 1):
        print(f"\n[{i}/{total_files}] {rel_path}")
        if download_file(rel_path, expected_size):
            success_count += 1
        else:
            fail_count += 1

    # Download qwen25OmniConfig files
    print("\n--- Downloading qwen25OmniConfig files ---")
    for j, filename in enumerate(QWEN_CONFIG_FILES, len(FILES) + 1):
        rel_path = f"qwen25OmniConfig/{filename}"
        print(f"\n[{j}/{total_files}] {rel_path}")
        if download_file(rel_path):
            success_count += 1
        else:
            fail_count += 1

    # Summary
    print("\n" + "=" * 60)
    print(f"Download complete: {success_count}/{total_files} files OK")
    if fail_count > 0:
        print(f"Failed: {fail_count} files")
    print("=" * 60)


if __name__ == "__main__":
    main()
