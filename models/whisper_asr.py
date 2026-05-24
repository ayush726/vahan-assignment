"""OpenAI Whisper — local inference, no API key needed."""

from pathlib import Path
import whisper
from .base import BaseASR


class WhisperASR(BaseASR):
    def __init__(self, model_size: str = "large-v3"):
        super().__init__(f"Whisper-{model_size}")
        print(f"  Loading Whisper {model_size} (may download on first run)...")
        self.model = whisper.load_model(model_size)
        print(f"  Whisper {model_size} ready.")

    def _transcribe(self, audio_path: Path) -> str:
        # language="hi" biases toward Hindi/Hinglish; Whisper still handles
        # English words in code-switched speech naturally.
        result = self.model.transcribe(
            str(audio_path),
            language="hi",
            task="transcribe",
            fp16=False,  # safe default; set True if GPU available
        )
        return result["text"]
