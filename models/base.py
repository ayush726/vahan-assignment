"""Abstract base class for all ASR backends."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ASRResult:
    model_name: str
    audio_file: str
    transcript: str
    latency_ms: float
    error: str = None

    @property
    def ok(self) -> bool:
        return self.error is None


class BaseASR(ABC):
    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def _transcribe(self, audio_path: Path) -> str:
        """Run inference on a 16kHz mono WAV file. Return raw transcript string."""

    def transcribe(self, audio_path: Path) -> ASRResult:
        """Public entry point: wraps _transcribe with timing and error capture."""
        t0 = time.perf_counter()
        try:
            transcript = self._transcribe(Path(audio_path))
            error = None
        except Exception as e:
            transcript = ""
            error = str(e)
        latency_ms = (time.perf_counter() - t0) * 1000

        return ASRResult(
            model_name=self.model_name,
            audio_file=str(audio_path),
            transcript=transcript.strip() if transcript else "",
            latency_ms=round(latency_ms, 1),
            error=error,
        )
