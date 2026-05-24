"""Convert any audio format to 16kHz mono WAV — the universal ASR input format."""

from pathlib import Path
from pydub import AudioSegment
from config import SUPPORTED_AUDIO_FORMATS, PROCESSED_DIR


def to_wav_16k(audio_path: Path, output_dir: Path = None) -> Path:
    """
    Convert audio file to 16kHz mono WAV.
    Returns path to the converted file (or original if already correct format).
    """
    audio_path = Path(audio_path)
    if audio_path.suffix.lower() not in SUPPORTED_AUDIO_FORMATS:
        raise ValueError(f"Unsupported format '{audio_path.suffix}'. Supported: {SUPPORTED_AUDIO_FORMATS}")

    out_dir = output_dir or PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (audio_path.stem + ".wav")

    if out_path.exists():
        return out_path

    audio = AudioSegment.from_file(str(audio_path))
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    audio.export(str(out_path), format="wav")
    return out_path


def preprocess_all(audio_paths: list[Path], output_dir: Path = None) -> dict[str, Path]:
    """
    Batch convert a list of audio files.
    Returns dict: original filename stem -> processed WAV path.
    """
    results = {}
    for path in audio_paths:
        try:
            wav_path = to_wav_16k(path, output_dir)
            results[path.stem] = wav_path
        except Exception as e:
            print(f"  [preprocess] SKIP {path.name}: {e}")
    return results
