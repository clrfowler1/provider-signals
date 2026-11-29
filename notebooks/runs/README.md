# LLM prompt log

Runs of `scripts/llm_baseline.py` on a free Colab T4 GPU through Ollama, using `notebooks/llm_baseline_colab.ipynb`. Model `gemma3:12b`, temperature 0, seed 2026, the same 5 grouped folds as `baselines.py cv`.

This folder keeps each run's exact prompt and settings:

- `llm_<model>[-v2]_system_prompt.txt`: the instructions the model was given
- `llm_<model>[-v2]_cv_run_info.json`: model digest, Ollama version, options, and hashes of the codebook text and prompt

Predictions and evidence phrases contain bio text, so they stay in `~/nlp-data/results/` and out of the repo.

## v1 (November 25, 2026)

**Prompt.** The "What you label" and "The three signals" sections of `codebook.md`, the negation and training rules, and the answer format: for each signal, the exact phrase from the text that justifies it and a 0/1 label.

**Settings.** Zero-shot and 6-shot. The 6 worked examples for each fold come from the other folds only: 1 trans positive, 1 LGBTQ-only positive, 1 sliding-scale positive and 3 bios negative on all three, all at most 300 words.

**Results on batches 1 and 2** (300 bios; F1 with 95% cluster-bootstrap CI; scored against the labels after the November 25 audit):

| Setting | LGBTQ | Trans | Sliding | Macro |
|---|---|---|---|---|
| 0-shot | 0.99 [0.97, 1.00] | 0.88 [0.81, 0.94] | 0.92 [0.87, 0.96] | 0.93 [0.90, 0.96] |
| 6-shot | 0.96 [0.93, 0.99] | 0.86 [0.79, 0.92] | 0.87 [0.81, 0.92] | 0.90 [0.86, 0.93] |

Against the labels before the audit, macro F1 was 0.92 (0-shot) and 0.89 (6-shot). The worked examples did not help.

**Error analysis (0-shot, before the audit).** Of the model's 32 errors, 28 were 15 trans misses and 13 sliding-scale false positives. Of these 28:

- 17 fell on two codebook rules: gender named in a welcome or diversity list (8 trans misses) and promises of affordability with no reduced fee (9 sliding false positives). On both, the model's answer matches the version 1 codebook, which version 2 reversed.
- 6 were plain misses: gender identity as a concern treated (4 trans) and a free consultation read as a sliding scale (2 sliding).
- 5 looked like labeling errors. The audit below confirmed 4 (3 trans, 1 sliding scale); the fifth, a sliding scale offered by another clinician in the practice, stayed 0 under a new codebook rule.

**Label audit.** Every label in batches 1 and 2 was rechecked against the trans and sliding-scale rules across all 300 bios, not only where a model disagreed. See the November 25 entry under Revisions in `codebook.md`. All models were rescored against the corrected labels.

## v2 (November 25, 2026)

**Change.** v1 plus a short reminder block restating four codebook rules:

- gender named in a welcome list → trans = 1;
- gender identity as a concern treated → trans = 1;
- an acronym alone → trans = 0;
- affordability, free consultations or payment plans with no reduction → sliding scale = 0.

The quoted examples in the reminders come from the codebook, not from bios. The prompt also includes the codebook's new November 25 rule on another clinician's sliding scale.

**Settings.** Zero-shot only, since the worked examples did not help in v1.

**Results on batches 1 and 2** (scored against the labels after the audit):

| Setting | LGBTQ | Trans | Sliding | Macro |
|---|---|---|---|---|
| 0-shot | 1.00 [0.98, 1.00] | 0.96 [0.92, 0.99] | 0.94 [0.90, 0.98] | 0.97 [0.95, 0.98] |

Trans recall rose from 0.80 to 0.95 (57 of 60 positives) with precision 0.97. Sliding-scale precision rose from 0.85 to 0.89; about 8 false positives remain. The evidence phrase was found word for word in 96–97% of the model's positives.

**Caveat.** v2 was written after seeing v1's errors on batches 1 and 2, so its cross-validation scores on them are optimistic, as the dictionary's are. Batch 3 is the fair test.

## Choice for batch 3

v2 zero-shot, chosen because it scored best on batches 1 and 2 (macro F1 0.97, against 0.93 for v1). Frozen on November 25 with the git tag `llm-frozen`, with no further prompt changes before batch 3 is scored. Because v2 was revised after seeing errors on these bios, its batch 1–2 scores are an upper bound; batch 3 gives the fair estimate.

## Batch 3, held-out test (November 28, 2026)

**Run.** v2 zero-shot, once, on the 150 batch 3 bios, using the files at tag `llm-frozen`. The codebook changed on November 28, after the freeze, so the current version would have produced a different prompt. The bios were uploaded without labels. The prompt and codebook hashes match the v2 cross-validation run (`81eda91f8d070050` and `6ebf6feeb4a9ff5a`); the record is `llm_gemma3-12b-v2_test_run_info.json`. All 150 answers were readable.

**Results** (scored once with `scripts/score_heldout.py`; F1 weighted to the pool of 5,507 eligible bios, with 95% stratified cluster-bootstrap CIs):

| Signal | F1 | Precision | Recall |
|---|---|---|---|
| LGBTQ | 0.87 | 0.76 | 1.00 |
| Trans | 0.53 [0.26, 0.93] | 0.36 | 1.00 |
| Sliding scale | 0.72 [0.52, 0.93] | 0.56 | 1.00 |
| Macro | 0.71 [0.57, 0.90] | | |

Counting the 150 sampled bios equally, macro F1 is 0.87.

**Errors.** The model missed no positive and made 12 false positives: "life transitions" and the LGBTQ acronym read as trans; affordability, cash pay and insurance read as a sliding scale; and 2 LGBTQ positives that followed from trans ⇒ LGBTQ.

**Reading.** Macro F1 fell from 0.97 in cross-validation to 0.87 on the batch 3 sample and 0.71 weighted to the pool. The false positives fall in the large strata with no keyword hit, where each bio stands for 33 to 66 bios in the pool. Weighted to the pool, the model's predictions imply too many positives: 4.8% trans-specific, against 1.7% by the hand labels.
