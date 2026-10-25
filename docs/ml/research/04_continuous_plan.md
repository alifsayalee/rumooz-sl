# 04. Continuous (sentence) recognition plan

## Why this shape
- No PSL sentence corpus with gloss labels exists for us, so we can't train a
  CTC sentence model and can't run Zuo's Step 1 (forced alignment) directly.
- Zuo 2024 shows a sliding ISOLATED model + voting can do online sentence
  recognition. Rastgoo 2026 shows a model trained only on isolated signs plus
  stitched fake sentences can find signs in continuous video.
- The psl.org.pk stories give real PSL sentences with subtitles: our real test
  set and a source of "signs in context".

## Pipeline
1. **Isolated model** trained on dictionary clips (+ other PSL data), landmarks only.
2. **Background class (BLANK):** rest frames the splitter cut away + arm raise/
   lower + transition frames in stitched sequences.
3. **Stitched training sequences** (`stitch.sample_stitch`): 2–4 signs, random
   order, raw cuts (Rastgoo). Optional `transition_frames` > 0 (our idea; test
   both against real story sentences).
4. **Zuo windows** (`stitch.window_crops`): one window per sign frame, size W,
   plus background windows. Keep `fg_mask` for an optional saliency loss.
5. **Inference:** window W, stride 1 → class probabilities →
   `OnlineDecoder(bag_size=7)` (Zuo) or `ThresholdDecoder(0.51)` (Rastgoo).
6. **Optional later:** gloss → Urdu/English sentence with a small text model
   (Zuo used wait-k with k=2 for online translation). Not needed for mid.

## Choosing W
Zuo: W=16 frames on 25 fps data ≈ 0.64 s ≈ average sign length there (their
ablation: W=8 worse, W=32 worse). Rastgoo: average sign length (50 frames).
For us: measure the average repetition length after splitting dictionary clips
(minus rest), at our fps; start with W ≈ that; try 0.75× and 1.25×.

## Story videos: "sign spotting" with subtitles (our version of Zuo's Step 1)
For each subtitle line (start time, end time, text):
1. Map subtitle words to dictionary glosses (English and Urdu lemma lookup;
   synonyms list by a signer).
2. Run the dictionary model with sliding windows over that line's time span.
3. For each candidate gloss, take the peak probability; accept if above a high
   threshold AND it is the window's top-1.
4. Save accepted windows as new training clips: `source=psl_story`,
   `qc_status=unchecked`.
5. A human spot-checks a sample (Zuo had an expert check 100 glosses → 93.4%).
   Only `qc_status=ok` clips go into training.
Why it helps: signs inside real sentences (co-articulation) and possibly new
signers, which stitching cannot provide. Subtitles are translations, not
glosses: word order differs (PSL is often SOV), some words have no sign, some
signs have no word. Expect low recall; aim for high precision.
Related work on this idea (cited in Zuo): sign spotting with dictionaries
(Momeni et al. 2020), mouthing cues (Albanie et al. 2020, BSL-1K), attention
(Varol et al. 2021).

## Evaluation
- **WER** on 30–50 story lines glossed by a fluent signer (real test) and on
  stitched validation sentences (sanity check only). Report both, clearly labelled.
- **Latency:** algorithmic latency = W / fps; per-window processing time on a
  mid-range Android phone; end-to-end time to first emitted sign.
- Don't compare our WER with Rastgoo's "accuracy".

## Honest scope for FYDP
Continuous recognition is a stretch goal, limited to everyday phrases. The
dictionary's "sentences" category (e.g. assalam-o-alaikum, thank you, come
here, see you later) gives phrase-level signs as single entries for free.
