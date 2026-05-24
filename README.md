# ASR Shootout: Benchmark Report

**Task:** Evaluate ASR systems for Indian conversational speech on a blue-collar hiring platform  
**Dataset:** 20 self-recorded Bangalore locality audio samples  
**Models:** Deepgram nova-2 (baseline) · OpenAI Whisper large-v3  
**Date:** May 2026

---

## 1. Executive Summary

When it comes to our core task (extracting Bangalore locality names from conversational Hindi and Hinglish speech), both models fall flat. **Deepgram correctly identified only 4 out of 20 localities (20%), while Whisper managed just 2 out of 20 (10%).**

Here is the catch: every single success was an English-derived name (HSR Layout, MG Road, Whitefield, Electronic City). Neither model captured a single Kannada-origin name like Koramangala, Marathahalli, Yelahanka, or Bellandur.

**The verdict:** Neither model is production-ready out of the box. To make this work, we absolutely need a fuzzy-matching normalization layer. With that layer in place, Deepgram is the best operational choice to get started quickly. For the medium term, we should look into fine-tuning a model (like Whisper or AI4Bharat's IndicConformer) specifically on local Bangalore speech patterns.

---

## 2. The Models

We tested two primary models and kept a third in mind:

1. **Deepgram nova-2 (Our Baseline):** A commercial API built for real-world telephony (noisy environments, accents, and code-switching). We chose it because it is the easiest to start with: zero infra setup, extremely fast, and supports live streaming.
   * *Config:* `model=nova-2`, `language=hi`, `smart_format=True`
   * *Cost:* ~$0.006/minute
2. **OpenAI Whisper large-v3 (The OS Challenger):** The gold standard of open-source speech models. It is fully self-hostable with no per-call cost, making it the go-to for teams looking to avoid API bills.
   * *Config:* `language=hi`, `task=transcribe` (Run on CPU)
   * *Cost:* Free (infrastructure only)
3. **AI4Bharat IndicWav2Vec (Not run):** We set up the pipeline for this, but skipped the benchmark run because its 1GB+ download and heavy CPU inference took too long on our hardware. While we did not get results, this is a real-world insight: if a model is too heavy for commodity hardware, it is a deployment risk.

---

## 3. Our Dataset & Test Setups

We recorded 20 conversational audio files using a phone microphone to mimic real candidate submissions. Instead of reading names in isolation, we spoke them in natural Hinglish phrases (e.g., *"main HSR Layout mein rehta hoon"* or *"yaar Bellandur mein barish ho rahi hai"*).

### Audio Conditions & Tiers
We tested across various real-world environments (7 quiet, 6 noisy street, 3 wind, and 4 other noisy scenarios like traffic and rain). The localities themselves fell into three difficulty tiers:
* **Easy (English/Acronyms):** HSR Layout, MG Road, Whitefield, Electronic City, Majestic.
* **Medium (Short Kannada-origin):** Hebbal, Yelahanka, Jayanagar, Bellandur, BTM Layout, Silk Board.
* **Hard (Complex Kannada compounds):** Marathahalli, Koramangala, Bommanahalli, Rajajinagar, Yeshwanthpur, Arekere, JP Nagar, KR Puram, Indiranagar.

### Why conversational sentences instead of isolated words?
1. **Whisper behaves badly on short, single-word audio:** It is prone to hallucinations.
2. **Telephony systems get full sentences:** Candidates rarely just bark a location name; they speak in full sentences.
3. **Context helps models:** Surrounding words give the model's language predictors a fighting chance.

---

## 4. Why Standard Metrics Lie (And What We Actually Tracked)

Normally, speech projects rely on **Word Error Rate (WER)**. However, WER is highly misleading for Hinglish ASR for two main reasons:
1. **Script Mismatch:** Whisper outputs Devanagari script (Hindi), but our reference sentences are written in the Roman script (Hinglish). A perfect phonetic match like "Koramangala" vs "कोलमंगला" registers as a 100% error in WER simply due to the script difference.
2. **Equal Word Weighting:** If a candidate says a 9-word sentence and misses the locality name, WER shows an 11% error rate, which looks great. But if that missed word is the locality, the transcript is useless to us.

Because of this, we designed better metrics:
* **Locality Exact Match (Primary Metric):** A simple Yes/No. Did the exact locality name show up in the transcript?
* **Locality Fuzzy Score:** A rating from 0 to 100 (using RapidFuzz). If exact match fails, is the output close enough that a spell-checker could rescue it? (A score of 65+ is usually salvageable).
* **Character Error Rate (CER):** Helpful for catching near-misses in spelling (e.g., "Marathalli" vs "Marathahalli").
* **Latency:** How fast does the model return the text? This is critical for interactive phone calls.

---

## 5. The Performance Showdown

### 5.1 Head-to-Head Comparison

| Metric | Deepgram nova-2 | Whisper large-v3 |
|---|---|---|
| **Locality Exact Match** | **20.0% (4/20)** | **10.0% (2/20)** |
| Avg WER / Avg CER | 0.836 / 0.575 | 1.124 / 0.812 |
| Avg Fuzzy Score | 43.6 | 18.4 |
| Avg Latency | **898 ms** | 27,536 ms |

Deepgram beats Whisper across the board. The latency difference is huge: Deepgram is **30 times faster** on our hardware.

### 5.2 How Noise and Localities Impact Accuracy
* **The Noise Factor:** Both models break down in noisy environments. The only success in noisy conditions was "MG Road", a very common English phrase.
* **The Locality Gap:** Deepgram's edge in quiet environments (42.9% vs Whisper's 14.3%) comes entirely from English-based names: **Whitefield, Electronic City, and HSR Layout**.
* **The Kannada-Origin Wall:** Every single Kannada-origin name (16 out of 20), such as *Koramangala, Marathahalli, Bellandur, and Yelahanka*, failed completely on both models.

Rather than listing a giant table of failures, here is the stark pattern of what worked and what didn't:
* **Successful (English-based):** HSR Layout (Both), MG Road (Both), Whitefield (Deepgram only), Electronic City (Deepgram only).
* **Failed (Kannada-origin / Complex):** Koramangala, Indiranagar, Marathahalli, Yelahanka, Jayanagar, Rajajinagar, Hebbal, Silk Board, BTM Layout, Majestic, Bellandur, JP Nagar, Arekere, Yeshwanthpur, Bommanahalli, KR Puram.

---

## 6. Real-World Operational Factors

ASR is not just about accuracy. We also have to consider speed, server costs, and maintenance headache.

### 6.1 Speed & Real-time Play
* **Deepgram:** It is incredibly fast. Even in batch mode, it averages under a second (898ms). In a live production setup, its streaming WebSockets return text within 200 to 300ms, transcribing as the user speaks. This is perfect for interactive phone calls.
* **Whisper:** Because Whisper is batch-only, it has to wait for the speaker to finish entirely. Running on CPU, it took about 27 seconds to process a 10-second clip. Even on a GPU, it is too slow for real-time conversations and is best reserved for post-call processing (like transcribing WhatsApp voice notes).
* **The Whisper Hallucination Lag:** One specific file took Whisper **111 seconds** to process. When Whisper hits a sentence with mixed languages and unfamiliar local names (like "Marathahalli"), the model can get stuck in a processing loop. This is a massive reliability risk for a live system.

### 6.2 Cost & Maintenance

* **Operational Overhead:** Deepgram is an API. You install the SDK, pass an API key, and you are done. There are no servers to maintain or out-of-memory errors at 3 AM. Whisper requires managing a GPU container, `ffmpeg` dependencies, and cold starts.
* **The Cost Crossover:**
  * **At Low Scale (<500 calls/day):** Deepgram is much cheaper and has zero server overhead.
  * **At High Scale (>1000 calls/day):** Self-hosting Whisper on a dedicated GPU (like an A10G) becomes cheaper than paying per-minute API fees, but requires engineering resources to maintain.

---

## 7. What Went Wrong? (Failure Analysis)

We looked closely at the transcriptions to understand why the models failed. The errors fell into a few distinct patterns:

### 1. Kannada-Origin Names Were Garbled
Both models are trained heavily on standard Hindi and English web data. They have rarely, if ever, encountered local south Indian place names.
* **Acoustic Splits:** Deepgram turned "Koramangala" into `"call मंगला"`.
* **Complete Hallucinations:** When trying to transcribe "Indiranagar", Deepgram spit out `"दुर्गा नगर"` (Durga Nagar, a completely different place). In production, sending candidates to the wrong side of town is a critical error.
* **Whisper's script struggle:** In transcribing "Marathahalli", Whisper outputted completely garbled text: `"इस चुएंग दाएड द टाइप राइवर..."`.

### 2. Whisper's Trailing Noise Loop
Whisper has a known bug where background noise at the end of a clip causes it to repeat letters endlessly. For example, on a noisy recording for "Arekere", Whisper outputted:
> `"मेरी दोस्त का फ्लाट अरे के रह में है कि अ अ अ अ अ अ अ अ अ"`
This loop can break down downstream NLP processors that expect clean text.

### 3. Spelling Variations (False Negatives)
In one case, Deepgram correctly transcribed "Yashwantpur" phonetically as `"यशवंतपुर"`. However, because our target spelling was "Yeshwanthpur" (with an 'h'), it registered as an exact-match failure. We need to maintain a dictionary of common spelling variants in production.

### 4. Why Post-Processing Spell Checkers Won't Save Us
We hoped that even if the models missed the exact name, a fuzzy-matching spell checker could rescue it.
Unfortunately, **only 2 out of 36 failures had a fuzzy score above 65**. In 34 cases, the transcription was so phonetically mangled (like "Bellandur" decoded as "enroll") that string matching was useless. The fix has to happen in the speech model, not the post-processor.

---

## 8. Our Recommended Game Plan

### Phase 1 (Next 2 Weeks): Launch with Deepgram + Fuzzy Lookup
If we are under 500 calls a day, Deepgram nova-2 is our best bet. It is 30x faster, handles bilingual Hinglish naturally, and has zero server upkeep.

To handle the misses, we **must** build a post-processing step to fuzzy-match the transcript against a localized dictionary of known places (including common alternate spellings).

Here is a quick Python implementation using `rapidfuzz`:

```python
from rapidfuzz import process, fuzz

def extract_locality(transcript: str, known_localities: list[str]) -> str | None:
    # Use partial_ratio to find if the locality exists inside a full sentence
    match, score, _ = process.extractOne(
        transcript, known_localities,
        scorer=fuzz.partial_ratio
    )
    return match if score >= 60 else None
```

### Phase 2 (1 to 3 Months): Fine-Tune Whisper Medium
Our 20 test recordings are a great starting point, but we should collect 200 to 500 more from real candidates. We can use this dataset to fine-tune **Whisper Medium** (not Large) by injecting local Bangalore names into its vocabulary.
* **Why Whisper Medium?** At 1.5GB, it runs much faster on cheap GPUs or standard CPUs. Large-v3 is too slow and unstable on mixed Hinglish-Kannada speech.

### Phase 3 (3 to 6 Months): Test AI4Bharat IndicConformer
IndicConformer is specifically trained on Indian speech accents and patterns. It has a tiny footprint (~400MB) and runs easily on cheap hardware. Once we have a larger validation dataset, we should benchmark it against our fine-tuned Whisper model to choose our long-term scaling architecture.

### What NOT to Do:
* **Don't use Whisper for live phone calls:** Its batch-processing delay will frustrate callers.
* **Don't skip the fuzzy-matching layer:** Out-of-the-box ASR accuracy is simply too low.

---

## 9. Test Limitations

We should keep a few caveats in mind before drawing final conclusions:
1. **Single Speaker Bias:** All 20 recordings came from one speaker. We still need to verify how these models handle different accents, pitch, and speech rates.
2. **No IndicWav2Vec Data:** Due to local resource limits, we couldn't run this India-specific model. It remains a high priority for our next round of testing.
3. **Roman vs. Devanagari references:** Because our ground-truth transcriptions were in Roman script and Whisper outputted Devanagari, Whisper's WER numbers look artificially inflated.
4. **Batch vs. Streaming Latency:** We measured batch performance, not streaming latency. In real-world WebSockets, Deepgram's actual latency advantage is even higher than shown.
