"""Prometheus metrics exposed at /metrics and charted by the bundled Grafana dashboard."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Info

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 21, 34, 60)

REQUESTS = Counter("va_requests_total", "API requests", ["endpoint", "status"])
STAGE_LATENCY = Histogram(
    "va_stage_latency_seconds", "Latency per pipeline stage", ["stage", "engine"], buckets=LATENCY_BUCKETS
)
LANGUAGE = Counter("va_language_total", "Conversations per detected language", ["language"])
LLM_TOKENS = Counter("va_llm_tokens_total", "Tokens processed by the LLM", ["kind"])
LLM_TOKENS_PER_SECOND = Gauge("va_llm_tokens_per_second", "Completion tokens/s of the last LLM call")
FALLBACKS = Counter("va_engine_fallback_total", "Times a stage fell back to its mock engine", ["stage"])
AUDIO_IN = Histogram("va_audio_input_seconds", "Length of spoken input", buckets=(1, 2, 4, 8, 15, 30, 60, 120))
AUDIO_OUT = Histogram("va_audio_output_seconds", "Length of spoken reply", buckets=(1, 2, 4, 8, 15, 30, 60, 120))
TTS_RTF = Gauge("va_tts_real_time_factor", "TTS seconds of compute per second of audio (lower is better)")
ACTIVE_SESSIONS = Gauge("va_active_sessions", "Conversation sessions held in memory")
GPU_AVAILABLE = Gauge("va_gpu_available", "1 if PyTorch sees a ROCm/CUDA GPU")
GPU_MEMORY = Gauge("va_gpu_memory_bytes", "GPU memory used by PyTorch", ["kind"])
BUILD = Info("va_build", "Assistant build and engine configuration")


def update_gpu_metrics() -> dict:
    """Refresh GPU gauges; returns a summary for /health."""
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            GPU_AVAILABLE.set(1)
            GPU_MEMORY.labels("allocated").set(torch.cuda.memory_allocated())
            GPU_MEMORY.labels("reserved").set(torch.cuda.memory_reserved())
            return {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "rocm": getattr(torch.version, "hip", None),
                "memory_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
            }
    except Exception:
        pass
    GPU_AVAILABLE.set(0)
    return {"available": False}
