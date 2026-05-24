"""AI4Bharat IndicWav2Vec — open-source Hindi ASR, trained on Indian speech."""

from pathlib import Path
import numpy as np
import torch
import soundfile as sf
import librosa
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from .base import BaseASR

# Model trained by AI4Bharat on diverse Indian Hindi speech
MODEL_ID = "ai4bharat/indicwav2vec_v1_hindi"


class IndicWav2VecASR(BaseASR):
    def __init__(self, model_id: str = MODEL_ID):
        super().__init__("AI4Bharat-IndicWav2Vec")
        print(f"  Loading {model_id} (downloads ~1 GB on first run)...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"  IndicWav2Vec ready on {self.device}.")

    def _transcribe(self, audio_path: Path) -> str:
        # Load and resample to 16kHz mono (in case preprocess missed it)
        audio, sr = librosa.load(str(audio_path), sr=16000, mono=True)

        inputs = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        predicted_ids = torch.argmax(logits, dim=-1)
        transcript = self.processor.batch_decode(predicted_ids)[0]
        return transcript
