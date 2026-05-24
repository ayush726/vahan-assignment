from pathlib import Path

BASE_DIR = Path(__file__).parent
RECORDINGS_DIR = BASE_DIR / "recordings"
PROCESSED_DIR = BASE_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
METADATA_FILE = BASE_DIR / "metadata.csv"

# Whisper model size: "tiny" | "base" | "small" | "medium" | "large-v3"
# large-v3 is most accurate; use "medium" if VRAM is tight
WHISPER_MODEL_SIZE = "large-v3"

# Set to False to skip a model (e.g., if no API key yet)
ENABLE_DEEPGRAM = True
ENABLE_WHISPER = True
ENABLE_INDIC = True  # AI4Bharat IndicWav2Vec (downloads ~1GB on first run)

# Deepgram model and language
DEEPGRAM_MODEL = "nova-2"
DEEPGRAM_LANGUAGE = "hi"  # Hindi; Deepgram auto-handles Hinglish

# HuggingFace model ID for AI4Bharat IndicWav2Vec (Hindi)
INDIC_MODEL_ID = "ai4bharat/indicwav2vec_v1_hindi"

# All Bangalore localities referenced in the assignment
BANGALORE_LOCALITIES = [
    "Koramangala", "Indiranagar", "Whitefield", "Electronic City",
    "Marathahalli", "Jayanagar", "Rajajinagar", "Hebbal", "Yelahanka",
    "Banashankari", "HSR Layout", "BTM Layout", "Majestic", "Silk Board",
    "Bellandur", "Sarjapur", "Bommanahalli", "KR Puram", "Peenya",
    "Yeshwanthpur", "Byatarayanapura", "Kadugondanahalli", "Hesaraghatta",
    "Chikkabanavara", "Rajarajeshwarinagar", "Kothanur Dinne", "Thanisandra",
    "Doddanekundi", "Kengeri Upanagara", "Thalaghattapura",
]

SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".mp4", ".webm"}
