"""Small audio helpers built on the standard library and numpy."""

from __future__ import annotations

import io
import wave

import numpy as np


def float_to_wav_bytes(samples: np.ndarray | list[float], sample_rate: int) -> bytes:
    """Encode mono float samples in [-1, 1] as 16-bit PCM WAV."""
    data = np.asarray(samples, dtype=np.float32).flatten()
    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def wav_duration(data: bytes) -> float | None:
    """Duration in seconds of a WAV payload, or None if it is not a readable WAV."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    except Exception:
        return None
