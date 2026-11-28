"""Model Registry wiring all configured ASR, Aligner, Separator, and GGUF Translation adapters."""

from __future__ import annotations

from app.adapters.asr_funasr import FunASRNanoAdapter, SenseVoiceAdapter
from app.adapters.asr_qwen3 import Qwen3ASRAdapter, Qwen3ForcedAlignerAdapter
from app.adapters.decision_laya import LayaDecisionAdapter
from app.adapters.diarization_nemotron import NemotronDiarizationAdapter
from app.adapters.emotion_analyzer import DramaEmotionAdapter
from app.adapters.separators import BSRoFormerSeparatorAdapter, TigerDnRSeparatorAdapter
from app.adapters.speaker_campp import CAMPlusPlusEmbeddingAdapter
from app.adapters.translator_gguf import GGUFTranslatorAdapter
from app.adapters.tts_chatterbox import (
    ChatterboxTTSAdapter,
    MockTTSAdapter,
    default_chatterbox_spec,
    default_mock_tts_spec,
)
from app.adapters.tts_cosyvoice import CosyVoice3Adapter, default_cosyvoice3_spec
from app.adapters.tts_qwen3 import Qwen3TTSAdapter, default_qwen3_tts_spec
from app.adapters.vsr_watermark import VSRLaMaAdapter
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

    # 6. Video Watermark Removal (VSR Big-LaMa TorchScript GPU Inpainter)
    mm.register(
        ModelSpec(
            key="vsr-big-lama",
            display_name="VSR Big-LaMa (Watermark Remover)",
            category="inpaint",
            model_id="fashn-ai/LaMa/big-lama.pt",
            estimated_vram_mb=1500,
            default_precision="float32",
            description="VSR Big-LaMa neural inpainter for auto-detected corner Bilibili watermarks.",
            phase=3,
            role="watermark_removal",
        ),
        lambda spec: VSRLaMaAdapter(spec, models_dir=settings.resolved_models_dir()),
    )

    # 7. Speaker Diarization (NVIDIA Nemotron-3-Diarization ONNX)
    mm.register(
        ModelSpec(
            key="nemotron-3-diarization",
            display_name="Nemotron-3 Diarization (100M ONNX)",
            category="diarization",
            model_id="nvidia/Nemotron-3-Diarization",
            estimated_vram_mb=900,
            requires_gpu=False,
            default_precision="float32",
            description="100M Streaming Sortformer 10ms multi-speaker & overlap diarization (ONNX CUDA/CPU).",
            phase=3,
            role="speaker_diarization",
        ),
        lambda spec: NemotronDiarizationAdapter(spec, models_dir=settings.resolved_models_dir()),
    )

    # 8. Speaker Embedding (3D-Speaker CAM++ for Persistent Character Registry)
    mm.register(
        ModelSpec(
            key="campp-3dspeaker",
            display_name="3D-Speaker CAM++",
            category="speaker_embedding",
            model_id="iic/speech_campplus_sv_zh-cn_16k-common",
            estimated_vram_mb=500,
            requires_gpu=False,
            default_precision="float32",
            description="Mandarin-tuned CAM++ speaker embedding extractor for cross-episode character matching.",
            phase=3,
            role="speaker_embedding",
        ),
        lambda spec: CAMPlusPlusEmbeddingAdapter(spec),
    )

    # 9. Multimodal Emotion & Delivery Analyzer
    mm.register(
        ModelSpec(
            key="drama-emotion-hybrid",
            display_name="Drama Multimodal Emotion Analyzer",
            category="emotion",
            model_id="pipe/drama-emotion-hybrid",
            estimated_vram_mb=0,
            requires_gpu=False,
            default_precision="float32",
            description="Audio acoustics + Chinese transcript + dialogue context emotion & delivery analyzer.",
            phase=3,
            role="emotion_analysis",
        ),
        lambda spec: DramaEmotionAdapter(spec),
    )

    # 10. Pluggable Expressive TTS Adapters (Phase 5)
    mm.register(
        default_qwen3_tts_spec("Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
        lambda spec: Qwen3TTSAdapter(spec),
    )
    mm.register(
        default_qwen3_tts_spec("Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
        lambda spec: Qwen3TTSAdapter(spec),
    )
    mm.register(
        ModelSpec(
            key="qwen3-tts-1.7b-custom",
            display_name="Qwen3-TTS-12Hz-1.7B-CustomVoice",
            category="tts",
            model_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            estimated_vram_mb=4600,
            requires_gpu=True,
            default_precision="bfloat16",
            description="Qwen3-TTS 1.7B CustomVoice with natural-language emotion & delivery instructions.",
            phase=5,
            role="optional",
        ),
        lambda spec: Qwen3TTSAdapter(spec),
    )
    mm.register(
        default_cosyvoice3_spec(),
        lambda spec: CosyVoice3Adapter(spec),
    )
    mm.register(
        default_chatterbox_spec(),
        lambda spec: ChatterboxTTSAdapter(spec),
    )
    mm.register(
        default_mock_tts_spec(),
        lambda spec: MockTTSAdapter(spec),
    )

    return mm
