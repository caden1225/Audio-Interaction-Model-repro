"""Root-level utilities for inference: model loading, device selection, checkpoint resolution."""

import json
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import lightning as L

from src.audiointeraction.config import Config
from src.audiointeraction.model import GPT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_best_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_checkpoint_paths(checkpoint_dir: str) -> Tuple[Path, Path, str, str]:
    """Return (model_config_dir, trained_checkpoint_dir, qwen_omni_ckpt, audio_tower_ckpt)."""
    d = Path(checkpoint_dir)
    if not d.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {d}")
    model_config_dir = d
    trained_checkpoint = d  # directory containing model-*.safetensors shards + index
    qwen_omni_ckpt = str(d / "qwen25OmniConfig")
    audio_tower_ckpt = str(d / "audiointeraction_ChunkwisedEncoder.pth")
    return model_config_dir, trained_checkpoint, qwen_omni_ckpt, audio_tower_ckpt


def load_model(fabric: L.Fabric, model_config_dir: Path, trained_checkpoint: Path):
    """Build GPT from config, load weights from safetensors shards, and wrap with fabric.

    Returns a _FabricModule so that `model.device` is available for callers.
    """
    from safetensors.torch import load_file

    config = Config.from_file(Path(model_config_dir) / "model_config.yaml")
    model = GPT(config)

    ckpt_dir = Path(trained_checkpoint)
    index_file = ckpt_dir / "model.safetensors.index.json"
    if not index_file.exists():
        raise FileNotFoundError(f"model.safetensors.index.json not found in {ckpt_dir}")

    with open(index_file) as f:
        index = json.load(f)

    shard_files = sorted(set(index["weight_map"].values()))
    state_dict = {}
    for shard_file in shard_files:
        shard_path = ckpt_dir / shard_file
        print(f"  Loading {shard_file}...")
        state_dict.update(load_file(str(shard_path), device="cpu"))

    model.load_state_dict(state_dict, strict=True)
    # Wrap with fabric so callers can use model.device and get precision casting
    return fabric.setup(model)


def load_audio_encoder(qwen_omni_ckpt: str, audio_tower_ckpt: str, device) -> torch.nn.Module:
    """Load the Qwen2.5-Omni audio tower with trained AudioInteraction weights."""
    from transformers import AutoConfig
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder

    print("Loading audio encoder config...")
    full_cfg = AutoConfig.from_pretrained(qwen_omni_ckpt, local_files_only=True)
    audio_cfg = full_cfg.thinker_config.audio_config

    print("Instantiating Qwen2_5OmniAudioEncoder...")
    enc = Qwen2_5OmniAudioEncoder(audio_cfg)

    print(f"Loading audio tower weights from {audio_tower_ckpt}...")
    state_dict = torch.load(audio_tower_ckpt, map_location="cpu", weights_only=False)
    # The .pth may be a raw state_dict or wrapped under "model"
    if isinstance(state_dict, dict) and "model" in state_dict and not any(
        k.startswith("model.") for k in state_dict
    ):
        state_dict = state_dict["model"]
    enc.load_state_dict(state_dict, strict=True)

    return enc.to(device).requires_grad_(False).eval()
