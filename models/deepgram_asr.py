"""Deepgram nova-2 — required baseline API model. Supports deepgram-sdk >= 7.x."""

import os
from pathlib import Path
from deepgram import DeepgramClient
from .base import BaseASR


class DeepgramASR(BaseASR):
    def __init__(self, api_key: str = None, model: str = "nova-2", language: str = "hi"):
        super().__init__(f"Deepgram-{model}")
        key = api_key or os.environ.get("DEEPGRAM_API_KEY")
        if not key:
            raise EnvironmentError(
                "DEEPGRAM_API_KEY not set. "
                "Get a free key at https://console.deepgram.com/signup "
                "then add it to .env: DEEPGRAM_API_KEY=your_key"
            )
        # v7 SDK: api_key must be passed as keyword argument
        self.client = DeepgramClient(api_key=key)
        self.model = model
        self.language = language

    def _transcribe(self, audio_path: Path) -> str:
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        response = self.client.listen.v1.media.transcribe_file(
            request=audio_bytes,
            model=self.model,
            language=self.language,
            smart_format=True,
            punctuate=True,
        )
        return response.results.channels[0].alternatives[0].transcript
