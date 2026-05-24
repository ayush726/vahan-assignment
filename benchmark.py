"""
ASR Shootout — main benchmark script.

Usage:
    python benchmark.py                          # run all enabled models
    python benchmark.py --models whisper         # only Whisper (no API keys needed)
    python benchmark.py --models whisper deepgram
    python benchmark.py --skip-preprocess        # reuse already-converted WAVs
"""

import argparse
import sys
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from tqdm import tqdm

load_dotenv()

# ── project imports ──────────────────────────────────────────────────────────
from config import (
    RECORDINGS_DIR, PROCESSED_DIR, RESULTS_DIR, METADATA_FILE,
    ENABLE_DEEPGRAM, ENABLE_WHISPER, ENABLE_INDIC,
    WHISPER_MODEL_SIZE,
)
from preprocess import to_wav_16k
from metrics import compute_all_metrics
from analysis import model_summary_table, condition_breakdown, failure_analysis, save_charts


# ── helpers ──────────────────────────────────────────────────────────────────

def load_metadata() -> pd.DataFrame:
    if not METADATA_FILE.exists():
        sys.exit(f"[ERROR] metadata.csv not found at {METADATA_FILE}. "
                 "Fill in the template and re-run.")
    df = pd.read_csv(METADATA_FILE)
    required = {"filename", "locality", "sentence", "condition", "language"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"[ERROR] metadata.csv is missing columns: {missing}")
    return df


def resolve_audio_files(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'audio_path' column; drop rows where file is not found."""
    def find(filename):
        p = RECORDINGS_DIR / filename
        if p.exists():
            return p
        # Also try directly in voice/ root
        p2 = Path(__file__).parent / filename
        return p2 if p2.exists() else None

    df = df.copy()
    df["audio_path"] = df["filename"].apply(find)
    missing = df[df["audio_path"].isna()]
    if not missing.empty:
        print(f"\n[WARN] {len(missing)} file(s) not found — skipping:")
        for _, row in missing.iterrows():
            print(f"  {row['filename']}")
    return df[df["audio_path"].notna()].reset_index(drop=True)


def preprocess_files(df: pd.DataFrame, skip: bool = False) -> pd.DataFrame:
    """Convert all audio files to 16kHz mono WAV; store path in 'wav_path'."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    wav_paths = []
    print("\n[1/4] Preprocessing audio files...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  convert"):
        out = PROCESSED_DIR / (Path(row["filename"]).stem + ".wav")
        if skip and out.exists():
            wav_paths.append(out)
        else:
            try:
                wav_paths.append(to_wav_16k(row["audio_path"], PROCESSED_DIR))
            except Exception as e:
                print(f"\n  [SKIP] {row['filename']}: {e}")
                wav_paths.append(None)
    df["wav_path"] = wav_paths
    return df[df["wav_path"].notna()].reset_index(drop=True)


def build_models(selected: list[str]) -> dict:
    """Instantiate only the requested/enabled models."""
    from models import WhisperASR, DeepgramASR, IndicWav2VecASR

    registry = {}

    if "whisper" in selected and ENABLE_WHISPER:
        registry["whisper"] = lambda: WhisperASR(model_size=WHISPER_MODEL_SIZE)

    if "deepgram" in selected and ENABLE_DEEPGRAM:
        registry["deepgram"] = lambda: DeepgramASR()

    if "indic" in selected and ENABLE_INDIC:
        registry["indic"] = lambda: IndicWav2VecASR()

    loaded = {}
    print("\n[2/4] Loading models...")
    for key, factory in registry.items():
        try:
            loaded[key] = factory()
        except Exception as e:
            print(f"  [SKIP] {key}: {e}")

    if not loaded:
        sys.exit("[ERROR] No models loaded. Check API keys and model flags in config.py.")
    return loaded


def run_inference(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Run every model on every audio file; return flat results DataFrame."""
    records = []
    print(f"\n[3/4] Running inference ({len(models)} model(s) × {len(df)} file(s))...")

    for model_key, model in models.items():
        print(f"\n  Model: {model.model_name}")
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"    {model_key}"):
            result = model.transcribe(row["wav_path"])

            if result.error:
                print(f"\n    [WARN] {result.error[:80]}")

            metrics = compute_all_metrics(
                reference_sentence=row["sentence"],
                locality=row["locality"],
                transcript=result.transcript,
            )

            records.append({
                "model": result.model_name,
                "filename": row["filename"],
                "locality": row["locality"],
                "sentence": row["sentence"],
                "condition": row["condition"],
                "language": row["language"],
                "latency_ms": result.latency_ms,
                "error": result.error,
                **metrics,
            })

    return pd.DataFrame(records)


def print_summary(results: pd.DataFrame):
    print("\n" + "=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)

    summary = model_summary_table(results)
    print("\n── Model comparison (sorted by Locality Accuracy) ──")
    print(summary.to_string())

    cond = condition_breakdown(results)
    if not cond.empty:
        print("\n── Locality Accuracy (%) by condition ──")
        print(cond.to_string())

    fails = failure_analysis(results)
    if not fails.empty:
        print(f"\n── Top failure cases per model ──")
        for model, group in fails.groupby("model"):
            print(f"\n  {model}:")
            for _, row in group.head(3).iterrows():
                print(f"    [{row['condition']}] {row['locality']}")
                print(f"      REF: {row.get('sentence', '')}")
                print(f"      HYP: {row['transcript']}")
                print(f"      WER={row['wer']:.2f}  fuzzy={row['locality_fuzzy_score']:.0f}")


def save_results(results: pd.DataFrame):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(RESULTS_DIR / "raw_results.csv", index=False)
    model_summary_table(results).to_csv(RESULTS_DIR / "model_summary.csv")
    condition_breakdown(results).to_csv(RESULTS_DIR / "condition_breakdown.csv")
    failure_analysis(results).to_csv(RESULTS_DIR / "failure_analysis.csv", index=False)

    print(f"\n  CSVs saved to {RESULTS_DIR}/")


# ── entry point ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="ASR Shootout Benchmark")
    parser.add_argument(
        "--models", nargs="+",
        choices=["whisper", "deepgram", "indic"],
        default=["whisper", "deepgram", "indic"],
        help="Which ASR models to run (default: all)",
    )
    parser.add_argument(
        "--skip-preprocess", action="store_true",
        help="Reuse already-converted WAVs in processed/ (faster re-runs)",
    )
    parser.add_argument(
        "--no-charts", action="store_true",
        help="Skip generating PNG charts",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 65)
    print("ASR SHOOTOUT — Bangalore Locality Speech Benchmark")
    print("=" * 65)
    print(f"Models requested : {args.models}")
    print(f"Recordings dir   : {RECORDINGS_DIR}")
    print(f"Metadata file    : {METADATA_FILE}")

    df = load_metadata()
    print(f"\nMetadata loaded  : {len(df)} samples")

    df = resolve_audio_files(df)
    print(f"Files found      : {len(df)}")

    if df.empty:
        sys.exit("[ERROR] No audio files found. Put recordings in the 'recordings/' folder "
                 "and update filenames in metadata.csv.")

    df = preprocess_files(df, skip=args.skip_preprocess)

    models = build_models(args.models)
    results = run_inference(df, models)

    print("\n[4/4] Saving results and charts...")
    save_results(results)
    if not args.no_charts:
        save_charts(results)

    print_summary(results)
    print(f"\nDone. All outputs in: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
