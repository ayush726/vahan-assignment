"""
Metrics for ASR evaluation.

Beyond standard WER/CER, we track Locality Accuracy — whether the specific
entity (the neighbourhood name) was correctly captured. This is the metric
that actually matters for a hiring platform doing location extraction.
"""

import re
from rapidfuzz import fuzz
import jiwer


_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])


def _normalize(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate. Returns 1.0 if reference is empty."""
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 0.0
    if not hyp:
        return 1.0
    try:
        return jiwer.wer(ref, hyp, reference_transform=_TRANSFORM, hypothesis_transform=_TRANSFORM)
    except Exception:
        return 1.0


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate. Complementary to WER for long locality names."""
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 0.0
    if not hyp:
        return 1.0
    try:
        return jiwer.cer(ref, hyp)
    except Exception:
        return 1.0


def locality_exact_match(locality: str, transcript: str) -> bool:
    """True if the locality name appears verbatim (case-insensitive) in transcript."""
    return locality.lower() in transcript.lower()


def locality_fuzzy_score(locality: str, transcript: str) -> float:
    """
    Partial fuzzy match score (0–100) for locality in transcript.
    Useful for near-misses like "Marathalli" vs "Marathahalli".
    """
    if not transcript:
        return 0.0
    return fuzz.partial_ratio(locality.lower(), transcript.lower())


def compute_all_metrics(
    reference_sentence: str,
    locality: str,
    transcript: str,
) -> dict:
    """Return all metrics for a single (reference, transcript) pair."""
    return {
        "wer": round(compute_wer(reference_sentence, transcript), 4),
        "cer": round(compute_cer(reference_sentence, transcript), 4),
        "locality_exact_match": locality_exact_match(locality, transcript),
        "locality_fuzzy_score": round(locality_fuzzy_score(locality, transcript), 1),
        "transcript": transcript,
    }
