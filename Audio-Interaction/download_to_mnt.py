#!/usr/bin/env python3
"""Download AudioInteraction model from hf-mirror.com with resume support."""
import os
import requests
import time

BASE_URL = "https://hf-mirror.com/zhifeixie/AudioInteraction/resolve/main"
LOCAL_DIR = "/mnt/Audio-Interaction-checkpoints"
CHUNK_SIZE = 1024 * 1024  # 1MB chunks

# All files to download with their relative paths
FILES = [
    ("config.json", 683),
    ("generation_config.json", 138),
    ("model_config.yaml", 795),
    ("hyperparameters.yaml", 554),
    ("tokenizer_config.json", 7230),
    ("model.safetensors.index.json", 21900),
    ("tokenizer.json", 7030000),
    ("audiointeraction_ChunkwisedEncoder.pth", 1374389535),
    ("model-00001-of-00004.safetensors", 4232052736),
    ("model-00002-of-00004.safetensors", 4208975872),
    ("model-00003-of-00004.safetensors", 4208975872),
    ("model-00004-of-00004.safetensors", 1943478272),
]

QWEN_CONFIG_FILES = [
    ".gitattributes", "LICENSE", "README.md", "added_tokens.json",
    "chat_template.json", "config.json", "generation_config.json",
    "merges.txt", "model.safetensors.index.json", "preprocessor_config.json",
    "special_tokens_map.json", "spk_dict.pt", "tokenizer.json",
    "tokenizer_config.json", "vocab.json",
]

def format_size(size):
    if size > 1024*1024*1024:
        return f"{size/1024/1024/1024:.2f}GB"
    elif size > 1024*1024:
        return f"{size/1024/1024:.1f}MB"
    elif size > 1024:
        return f"{size/1024:.1f}KB"
    return f"{size}B"

def download_file(rel_path, expected_size=None, max_retries=5):
    url = f"{BASE_URL}/{rel_path}"
    local_path = os.path.join(LOCAL_DIR, rel_path)
    os.makedirs(os.path.dirname(local_path) if "/" in rel_path else LOCAL_DIR, exist_ok=True)

    existing_size = os.path.getsize(local_path) if os.path.exists(local_path) else 0
    if existing_size > 0 and expected_size and existing_size >= expected_size:
        print(f"  [SKIP] {rel_path} ({format_size(existing_size)})")
        return True

    for attempt in range(1, max_retries + 1):
        try:
            headers = {}
            resume_from = 0
            if os.path.exists(local_path):
                resume_from = os.path.getsize(local_path)
                if resume_from > 0:
                    headers["Range"] = f"bytes={resume_from}-"

            r = requests.get(url, headers=headers, timeout=120, stream=True)

            if r.status_code == 200:
                mode = "wb"
                downloaded = 0
            elif r.status_code == 206:
                mode = "ab"
                downloaded = resume_from
                print(f"  [RESUME] {rel_path} from {format_size(resume_from)}")
            elif r.status_code == 416:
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

            print(f"  [DOWNLOAD] {rel_path} ({format_size(total_size)})")
            with open(local_path, mode) as f:
                for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)

            final_size = os.path.getsize(local_path)
            print(f"  [OK] {rel_path} ({format_size(final_size)})")
            return True

        except Exception as e:
            print(f"  [RETRY {attempt}/{max_retries}] {rel_path}: {str(e)[:100]}")
            if attempt < max_retries:
                time.sleep(15 * attempt)
            else:
                print(f"  [FAIL] {rel_path}")
                return False
    return False

def main():
    print("=" * 60)
    print("AudioInteraction Model Download to /mnt")
    print(f"Source: {BASE_URL}")
    print(f"Target: {LOCAL_DIR}")
    print("=" * 60)

    os.makedirs(LOCAL_DIR, exist_ok=True)
    total_files = len(FILES) + len(QWEN_CONFIG_FILES)
    success_count = 0

    # Download main files
    print("\n--- Main files ---")
    for i, (rel_path, expected_size) in enumerate(FILES, 1):
        print(f"\n[{i}/{total_files}] {rel_path}")
        if download_file(rel_path, expected_size):
            success_count += 1

    # Download qwen25OmniConfig files
    print("\n--- qwen25OmniConfig ---")
    for j, filename in enumerate(QWEN_CONFIG_FILES, len(FILES) + 1):
        rel_path = f"qwen25OmniConfig/{filename}"
        print(f"\n[{j}/{total_files}] {rel_path}")
        if download_file(rel_path):
            success_count += 1

    print("\n" + "=" * 60)
    print(f"Result: {success_count}/{total_files} files OK")
    print("=" * 60)

if __name__ == "__main__":
    main()
