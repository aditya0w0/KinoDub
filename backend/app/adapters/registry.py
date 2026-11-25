"""Model Registry wiring all configured ASR, Aligner, Separator, and GGUF Translation adapters."""

from __future__ import annotations

from app.adapters.asr_funasr import FunASRNanoAdapter, SenseVoiceAdapter
from app.adapters.asr_qwen3 import Qwen3ASRAdapter, Qwen3ForcedAlignerAdapter
from app.adapters.decision_laya import LayaDecisionAdapter
from app.adapters.separators import BSRoFormerSeparatorAdapter, TigerDnRSeparatorAdapter
from app.adapters.translator_gguf import GGUFTranslatorAdapter
from app.config import Settings
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelManager, ModelSpec, StatusCallback


def build_model_manager(
    settings: Settings,
    hardware: HardwareMonitor,
    *,
    status_callback: StatusCallback | None = None,
) -> ModelManager:
    """Instantiate ModelManager with the RTX 4070 accuracy-first model catalog."""
    mm = ModelManager(
        hardware=hardware,
        require_cuda=settings.require_cuda,
        vram_safety_margin_mb=settings.vram_safety_margin_mb,
        default_precision=settings.default_torch_dtype,
        status_callback=status_callback,
    )

    # 1. ASR Models
    mm.register(
        ModelSpec(
            key="qwen3-asr-1.7b",
            display_name="Qwen3-ASR-1.7B",
            category="asr",
            model_id="Qwen/Qwen3-ASR-1.7B",
            estimated_vram_mb=5500,
            default_precision=settings.default_torch_dtype,
            description="Primary high-accuracy Chinese Mandarin & drama dialogue ASR.",
            phase=1,
            role="primary",
        ),
        lambda spec: Qwen3ASRAdapter(spec),
    )

    mm.register(
        ModelSpec(
            key="fun-asr-nano",
            display_name="Fun-ASR-Nano",
            category="asr",
            model_id="FunAudioLLM/Fun-ASR-Nano-2512-hf",
            estimated_vram_mb=2400,
            default_precision=settings.default_torch_dtype,
            description="Secondary ASR for verifying uncertain or noisy Chinese drama segments.",
            phase=1,
            role="secondary",
        ),
        lambda spec: FunASRNanoAdapter(spec),
    )

    mm.register(
        ModelSpec(
            key="sensevoice-small",
            display_name="SenseVoice-Small",
            category="asr",
            model_id="FunAudioLLM/SenseVoiceSmall",
            estimated_vram_mb=1500,
            default_precision="float16",
            description="Lightweight fast ASR with emotion & acoustic event detection.",
            phase=1,
            role="lightweight",
        ),
        lambda spec: SenseVoiceAdapter(spec),
    )

    # 2. Forced Alignment
    mm.register(
        ModelSpec(
            key="qwen3-forced-aligner-0.6b",
            display_name="Qwen3-ForcedAligner-0.6B",
            category="aligner",
            model_id="Qwen/Qwen3-ForcedAligner-0.6B",
            estimated_vram_mb=2200,
            default_precision=settings.default_torch_dtype,
            description="Non-autoregressive forced aligner for tight subtitle timing post-ASR.",
            phase=1,
            role="optional",
        ),
        lambda spec: Qwen3ForcedAlignerAdapter(spec),
    )

    # 3. Translation (GGUF via llama-cpp-python CUDA)
    mm.register(
        ModelSpec(
            key="translator-gguf",
            display_name="GGUF Local LLM Translator",
            category="translator",
            model_id="local-gguf",
            estimated_vram_mb=6200,
            default_precision="gguf",
            description="Context-aware Chinese -> Indonesian drama translation via GGUF (llama.cpp CUDA).",
            phase=1,
            role="primary",
        ),
        lambda spec: GGUFTranslatorAdapter(
            spec,
            gguf_dir=settings.resolved_gguf_dir(),
            default_model_path=settings.default_gguf_model,
            default_backend=settings.gguf_backend,
            ollama_base_url=settings.ollama_base_url,
            llama_server_bin=settings.resolved_llama_server(),
            default_n_cpu_moe=settings.gguf_n_cpu_moe,
            default_cache_type_k=settings.gguf_cache_type_k,
            default_cache_type_v=settings.gguf_cache_type_v,
        ),
    )

    # 4. Source Separation (Optional)
    mm.register(
        ModelSpec(
            key="tiger-dnr",
            display_name="TIGER-DnR",
            category="separator",
            model_id="JusperLee/DBS-TIGER-DnR",
            estimated_vram_mb=3200,
            default_precision="float32",
            description="Dialogue/Music/SFX separation optimized for cinematic soundtracks.",
            phase=3,
            role="dialogue_separation",
        ),
        lambda spec: TigerDnRSeparatorAdapter(spec),
    )

    mm.register(
        ModelSpec(
            key="bs-roformer",
            display_name="BS-RoFormer",
            category="separator",
            model_id="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            estimated_vram_mb=4000,
            default_precision="float16",
            description="Optional high-SNR vocal/music separation for heavy BGM scenes.",
            phase=3,
            role="music_separation",
        ),
        lambda spec: BSRoFormerSeparatorAdapter(spec, models_dir=settings.resolved_models_dir()),
    )

    # 5. Decision Model (System 1 Multilingual Triage)
    mm.register(
        ModelSpec(
            key="laya-multilingual",
            display_name="Laya-Multilingual (322M)",
            category="decision",
            model_id="convaiinnovations/laya-multilingual",
            estimated_vram_mb=1000,
            default_precision="bfloat16",
            description="Non-autoregressive System 1 decision model for BGM bleed & ASR escalation triage.",
            phase=3,
            role="decision_triage",
        ),
        lambda spec: LayaDecisionAdapter(spec),
    )

    return mm
