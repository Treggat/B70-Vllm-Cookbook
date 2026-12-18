"""Qwen 4 with ears for vLLM: the stock Qwen4ExpForConditionalGeneration (XPU) plus the Qwen3-Omni audio encoder
and the projector trained by ears/train.py.

How a request flows:
  chat part {"type": "input_audio" | "audio_url"} -> vLLM's chat renderer puts get_placeholder_str("audio") =
  <|audio_start|><|audio_pad|><|audio_end|> into the text -> Qwen4EarsMultiModalProcessor turns the decoded 16 kHz
  waveform into Whisper mel features (same WhisperFeatureExtractor as training) and expands the single <|audio_pad|>
  into one per encoder output token (13 per second) -> Qwen4EarsForConditionalGeneration runs the mel through the
  encoder and the projector and writes the result over the <|audio_pad|> embeddings, exactly as ears/train.py did.
  Images and video keep the Qwen3-VL path untouched (a seat that sets their limits to 0 skips the vision tower; ours keeps image input on).

Selected with
  --model-class-overrides '{"Qwen4MoeForConditionalGeneration": "vllm_qwen4_ears.model:Qwen4EarsForConditionalGeneration"}'
  --limit-mm-per-prompt '{"image": 0, "video": 0, "audio": 2}'      (and NOT --language-model-only)
Adapter folder (QWEN4_EARS_ADAPTER, default /opt/b70/qwen4-ears/adapter) comes from serve/build_adapter.py:
  model.safetensors   audio_tower.* (bf16, Qwen3-Omni AuT) + audio_projector.* (fp32)
  config.json         audio_config, projector dims, token ids, max_audio_seconds
  preprocessor_config.json   the Captioner's WhisperFeatureExtractor settings
"""
from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature, WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.qwen2_5_omni_thinker import unpad_and_flat_audio_features
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
    _get_feat_extract_output_lengths,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalDataParser,
    Qwen3VLMultiModalProcessor,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.qwen4_exp.xpu.model import Qwen4ExpForConditionalGeneration, Qwen4ExpProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdate

logger = init_logger(__name__)

SAMPLE_RATE = 16000
AUDIO_PLACEHOLDER = "<|audio_start|><|audio_pad|><|audio_end|>"


# ---------------------------------------------------------------- adapter folder
def adapter_dir() -> Path:
    return Path(os.environ.get("QWEN4_EARS_ADAPTER", "/opt/b70/qwen4-ears/adapter"))


@lru_cache(maxsize=1)
def adapter_config() -> dict[str, Any]:
    cfg = json.loads((adapter_dir() / "config.json").read_text())
    cfg.setdefault("audio_token_id", 248076)
    cfg.setdefault("audio_start_token_id", 248070)
    cfg.setdefault("audio_end_token_id", 248071)
    cfg.setdefault("max_audio_seconds", 120)
    return cfg


@lru_cache(maxsize=1)
def feature_extractor() -> WhisperFeatureExtractor:
    return WhisperFeatureExtractor.from_pretrained(adapter_dir())


def audio_output_lengths(mel_frames: torch.Tensor) -> torch.Tensor:
    """Encoder output tokens for the given mel frame counts (13 per 100 frames = per second), the same formula
    as tools/train.py encoder_output_lengths."""
    return _get_feat_extract_output_lengths(mel_frames)


def max_audio_tokens() -> int:
    seconds = int(adapter_config()["max_audio_seconds"])
    return int(audio_output_lengths(torch.tensor(seconds * 100)))


def iter_adapter_weights() -> Iterable[tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    for f in sorted(adapter_dir().glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                yield k, sf.get_tensor(k)


# ---------------------------------------------------------------- processing
class Qwen4EarsProcessingInfo(Qwen4ExpProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None, "audio": None}

    def get_data_parser(self):
        # target_sr makes vLLM resample whatever arrives (mp3, 44.1 kHz wav, ...) to the encoder's 16 kHz mono
        return Qwen3VLMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata=True,
            target_sr=SAMPLE_RATE,
            target_channels=1,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int] | None = None) -> Mapping[str, int]:
        mm_counts = mm_counts or {}
        requested = {m for m, c in mm_counts.items() if c > 0}
        out: dict[str, int] = {}
        if requested & {"image", "video"}:
            vl = super().get_mm_max_tokens_per_item(seq_len=seq_len, mm_counts=mm_counts)
            out.update({m: vl[m] for m in ("image", "video") if m in requested and m in vl})
        if "audio" in requested:
            out["audio"] = max_audio_tokens()
        return out


class Qwen4EarsDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return super().get_dummy_text(mm_counts) + AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(self, seq_len: int, mm_counts: Mapping[str, int],
                          mm_options: MultiModalDummyOptions) -> MultiModalDataDict:
        data = dict(super().get_dummy_mm_data(seq_len, mm_counts, mm_options))
        seconds = int(adapter_config()["max_audio_seconds"])
        data["audio"] = self._get_dummy_audios(length=seconds * SAMPLE_RATE, num_audios=mm_counts.get("audio", 0),
                                               overrides=mm_options.get("audio"))
        return data


class Qwen4EarsMultiModalProcessor(Qwen3VLMultiModalProcessor):
    """Qwen3-VL's processor (images, video) plus audio -> mel features done here, since Qwen 4's HF processor
    knows nothing about audio."""

    def _get_hf_mm_inputs(self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]):
        hf = super()._get_hf_mm_inputs(mm_items, hf_kwargs)
        audios = hf.hf_data.pop("audio", None)  # the base renamed vLLM's "audios" to HF's "audio"
        if audios:
            fe = feature_extractor()
            mels, lens = [], []
            for audio in audios:
                wav = audio[0] if isinstance(audio, tuple) else audio
                wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                mel = fe(wav, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="do_not_pad",
                         truncation=False)["input_features"][0]
                mels.append(torch.from_numpy(np.ascontiguousarray(mel)))
                lens.append(mel.shape[1])
            hf.passthrough_data["input_audio_features"] = torch.cat(mels, dim=1)  # [n_mels, total frames]
            hf.passthrough_data["audio_feature_lengths"] = torch.tensor(lens, dtype=torch.long)
            if set(hf.hf_data) <= {"text"}:  # audio only: nothing left for the HF processor to do
                hf.hf_data.pop("text", None)
        return hf

    def _get_mm_fields_config(self, hf_inputs: BatchFeature,
                              hf_processor_mm_kwargs: Mapping[str, object]) -> Mapping[str, MultiModalFieldConfig]:
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        lens = hf_inputs.get("audio_feature_lengths", torch.empty((0,), dtype=torch.long)).flatten()
        fields["input_audio_features"] = MultiModalFieldConfig.flat_from_sizes("audio", lens, dim=1)
        fields["audio_feature_lengths"] = MultiModalFieldConfig.batched("audio", keep_on_cpu=True)
        return fields

    def _get_prompt_updates(self, mm_items: MultiModalDataItems, hf_processor_mm_kwargs: Mapping[str, Any],
                            out_mm_kwargs: MultiModalKwargsItems) -> Sequence[PromptUpdate]:
        updates = list(super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs))
        audio_token_id = int(adapter_config()["audio_token_id"])
        lens = out_mm_kwargs.get_data().get("audio_feature_lengths")
        out_lens = audio_output_lengths(torch.as_tensor(lens).flatten()).tolist() if lens is not None else []

        def audio_replacement(item_idx: int):
            n = int(out_lens[item_idx])
            if n <= 0:
                raise ValueError("the audio is too short to be represented inside the model")
            return [audio_token_id] * n

        updates.append(PromptReplacement(modality="audio", target=[audio_token_id], replacement=audio_replacement))
        return updates


# ---------------------------------------------------------------- model
class EarsProjector(nn.Module):
    """Same shape as tools/train.py Projector; kept in fp32 like in training."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_in, dtype=torch.float32)
        self.fc1 = nn.Linear(d_in, d_hidden, dtype=torch.float32)
        self.fc2 = nn.Linear(d_hidden, d_out, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x.float()))))


@MULTIMODAL_REGISTRY.register_processor(
    Qwen4EarsMultiModalProcessor,
    info=Qwen4EarsProcessingInfo,
    dummy_inputs=Qwen4EarsDummyInputsBuilder,
)
class Qwen4EarsForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_PLACEHOLDER
        return super().get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = adapter_config()
        audio_cfg = Qwen3OmniMoeAudioEncoderConfig(
            **{k: v for k, v in cfg["audio_config"].items() if k != "model_type"})
        proj = cfg["projector"]
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = Qwen3OmniMoeAudioEncoder(audio_cfg, prefix=maybe_prefix(prefix, "audio_tower"))
            self.audio_projector = EarsProjector(proj["d_in"], proj["d_hidden"], proj["d_out"])
        self.audio_token_id = int(cfg["audio_token_id"])
        logger.info("Qwen 4 ears: adapter %s (projector step %s), up to %s s / %d tokens of audio per clip",
                    adapter_dir(), cfg.get("projector_step"), cfg["max_audio_seconds"], max_audio_tokens())

    # -- audio inputs
    def _parse_and_validate_audio_input(self, **kwargs: object) -> dict[str, torch.Tensor] | None:
        feats = kwargs.get("input_audio_features")
        lens = kwargs.get("audio_feature_lengths")
        if feats is None:
            return None
        lens = torch.as_tensor(lens).flatten().cpu()
        if isinstance(feats, (list, tuple)) or (isinstance(feats, torch.Tensor) and feats.dim() == 3):
            feats = unpad_and_flat_audio_features(feats, lens)
        return {"input_features": feats, "audio_feature_lengths": lens}

    def _process_audio_input(self, audio_input: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        feats = audio_input["input_features"]
        lens = audio_input["audio_feature_lengths"]
        out_lens = audio_output_lengths(lens)
        hidden = self.audio_tower(feats.to(self.audio_tower.dtype), feature_lens=lens, aftercnn_lens=out_lens)
        emb = self.audio_projector(hidden).to(self.model_config.dtype)
        return tuple(emb.split(out_lens.tolist()))

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        by_modality: dict[str, Any] = {}
        for key in kwargs:  # kwargs order = the order of the modalities in the prompt
            if key in ("pixel_values", "image_embeds") and "image" not in by_modality:
                by_modality["image"] = self._parse_and_validate_image_input(**kwargs)
            if key in ("pixel_values_videos", "video_embeds") and "video" not in by_modality:
                by_modality["video"] = self._parse_and_validate_video_input(**kwargs)
            if key == "input_audio_features" and "audio" not in by_modality:
                by_modality["audio"] = self._parse_and_validate_audio_input(**kwargs)
        return by_modality

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not by_modality:
            return []
        out: tuple[torch.Tensor, ...] = ()
        for modality, inp in by_modality.items():
            if inp is None:
                continue
            if modality == "image":
                out += tuple(self._process_image_input(inp))
            elif modality == "video":
                out += tuple(self._process_video_input(inp))
            elif modality == "audio":
                out += self._process_audio_input(inp)
        return out

    # -- positions: Qwen3-VL's M-RoPE walks every multimodal item expecting an image/video grid. Audio tokens take
    # plain text positions (as in training and in Qwen3-Omni), so hide them from it.
    def get_mrope_input_positions(self, input_tokens: list[int], mm_features: list) -> tuple[torch.Tensor, int]:
        visual = [f for f in mm_features if f.modality in ("image", "video")]
        return super().get_mrope_input_positions(input_tokens, visual)

    # -- weights: the model folder's tensors, then the adapter's audio_tower.* and audio_projector.*
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(itertools.chain(weights, iter_adapter_weights()))
