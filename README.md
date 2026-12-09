# Detecting Affirming-Care and Fee Signals in Mental Health Provider Bios

**CMPS 6730 - Tulane University - Charlotte Fowler**

**Slides:** [clrfowler1.github.io/provider-signals](https://clrfowler1.github.io/provider-signals/) · **Report:** [report/report.pdf](report/report.pdf)

### Summary

**Goal :** This project labels mental health providers' Psychology Today free-response bio text according to three signals of interest. These signals include indications of LGBTQ-affirming care, transgender-specific care, and whether the provider offers a sliding scale or other reduced fee option. The goal of this project is to see how well a variety of natural language processing methods can detect each signal. Further research will explore how accurately this self-descriptive bio text reflects the services providers actually offer.

**Methods :** A written codebook with identifying criteria for each of the three signals was used to hand-label 450 bios : 300 development bios and 150 held-out testing bios. Each positive case was supported by rationale in the form of a quoted phrase from the bio that led to a positive classification.

Four models were tested :

1. a keyword dictionary with a negation check
2. TF-IDF with L1 logistic regression
3. Gemma 3 12B, prompt version 2, zero-shot, run with Ollama on a free Colab GPU
4. DistilBERT, fine-tuned with three seeds whose predictions were averaged

All models were compared with grouped 5-fold cross validation on the 300 development bios, with each provider's bios kept in the same fold. They were then scored once on the stratified held-out batch, weighted to a pool of 5,507 bios. Both the dictionary and the LLM prompt were frozen prior to drawing and scoring the test set. DistilBERT's settings were fixed in advance and never tuned on the test set.

**Conclusions :**

- All models performed similarly well during cross validation : macro F1 scores ranged from 0.90 to 0.97

- On the held-out batch, TF-IDF scored highest (0.82) and the LLM dropped the most (0.97 to 0.71). All four confidence intervals overlap, so no one model clearly outperformed the others

<img src="report/fig_macro_f1.png" width="450" alt="Macro F1 for each model in cross-validation, on the held-out sample, and weighted to the pool">

- Providers signal affirming care using a small, shared vocabulary : every held-out positive contained a dictionary keyword hit, and none of the 100 held-out bios without a keyword had any signal

- Different models produce different types of errors : the keyword dictionary had no false positives, but missed some true positive cases. The learned models caught all 8 trans-specific positives (the dictionary found 2), but are overly generous with positive classification, leading to false positives. The LLM missed no true positives at all but made the most false positives.

<img src="report/fig_pr.png" alt="Held-out precision and recall for each model and signal">

<img src="report/fig_errors.png" width="450" alt="Held-out misses and false positives by model and signal">

### Using this Repository

The bios, labels and provider IDs aren't included in this repository (see [Data and Privacy](#data-and-privacy)). Every command below except the tests needs access to the data, which the scripts expect in `~/nlp-data/`.

**Setup**

```
git clone https://github.com/clrfowler1/provider-signals.git
cd provider-signals
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The LLM and DistilBERT steps need a GPU, so they run in Google Colab rather than in this environment. Open `notebooks/llm_baseline_colab.ipynb` or `notebooks/bert_baseline_colab.ipynb` in Colab, choose a GPU runtime, and run the cells in order. Each notebook asks you to upload the scripts and label files it needs.

**Running the Pipeline**

```bash
# 1. Parse the saved profile pages into one row per provider
python scripts/parse_profiles.py RAW_DIR ~/nlp-data/parsed

# 2. Compare the keyword dictionary with the profile checkboxes
python scripts/baselines.py prevalence ~/nlp-data/parsed/profiles.csv ~/nlp-data/results/prevalence --text all

# 3. Draw a development batch to label
python scripts/baselines.py sample ~/nlp-data/parsed/profiles.csv ~/nlp-data/parsed --text all

# 4. Check the hand labels and merge them into a label file (once per batch)
python scripts/merge_labels.py LABELED.xlsx ~/nlp-data/parsed/labeling_sheet.csv ~/nlp-data/parsed/labeled.csv

# 5. Cross-validate the dictionary and TF-IDF on batches 1 and 2
python scripts/baselines.py cv ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv ~/nlp-data/results/cv

# 6. Cross-validate the LLM and DistilBERT (in Colab)
python llm_baseline.py run labeled.csv labeled_batch2.csv results --prompt v2 --shots 0
python llm_baseline.py score labeled.csv labeled_batch2.csv results --prompt v2 --shots 0
python bert_baseline.py cv labeled.csv labeled_batch2.csv results

# 7. Draw the held-out batch, then label and merge it as in step 4
python scripts/sample_heldout.py ~/nlp-data/parsed/profiles.csv ~/nlp-data/parsed --exclude ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv

# 8. Label the held-out batch with the LLM and DistilBERT (in Colab)
python llm_baseline.py run labeled.csv labeled_batch2.csv results --prompt v2 --shots 0 --test labeling_sheet_batch3.csv
python bert_baseline.py test labeled.csv labeled_batch2.csv results --sheet labeling_sheet_batch3.csv

# 9. Score every model once on the held-out batch, weighted to the pool
python scripts/score_heldout.py ~/nlp-data/parsed/labeled_batch3.csv ~/nlp-data/parsed/labeling_sheet_batch3_strata.csv ~/nlp-data/results/heldout_bert \
    --train ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv \
    --llm "LLM v2=~/nlp-data/results/llm_test/llm_gemma3-12b-v2_0shot_test.csv" "DistilBERT=~/nlp-data/results/bert/bert_distilbert-base-uncased_test.csv"

# 10. Check which TF-IDF terms fall outside the dictionary
python scripts/feature_importance.py ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv ~/nlp-data/results/features

# 11. Draw the report figures
python scripts/make_figures.py report
```

`RAW_DIR` is the folder of saved pages and `LABELED.xlsx` is the workbook labeled in Excel. For batch 2, step 3 adds `--exclude ~/nlp-data/parsed/labeled.csv --name labeling_sheet_batch2`. The dictionary and the LLM prompt were frozen before step 7. Run any script with `--help` for its options.

**Demo**

```bash
python demo/app.py
```

Then open http://127.0.0.1:5001 in a browser and type a made-up bio. The page shows the dictionary's matched keywords and TF-IDF's labels, with the words that pushed each label up or down. Press Ctrl+C to stop it. The demo trains TF-IDF on batches 1 and 2 when it starts, so it needs the label files in `~/nlp-data/parsed/` (or pass others with `--train`). It runs only on your own computer and saves nothing you type.

**Tests**

```bash
pytest tests/
```

The tests run without the data. They use short made-up texts and labels to check the keyword dictionary (including negation and trans ⇒ LGBTQ), the grouped folds, the precision/recall/F1 functions, the bootstrap intervals, and that the feature importance term matching agrees with the TF-IDF vectorizer.

### Contents

- [docs](docs): the presentation slides, a reveal.js deck published with GitHub Pages, with one Markdown file per slide in `docs/_posts`
- [scripts](scripts): the pipeline code (in place of the template's `nlp/` folder)
  - `parse_profiles.py`: parses the saved profile pages into one row per provider
  - `baselines.py`: the keyword dictionary, TF-IDF logistic regression, sampling of development batches and cross validation
  - `merge_labels.py`: checks a labeled workbook against the codebook and merges it into a label file
  - `llm_baseline.py`: labels bios with Gemma 3 12B through Ollama and scores it
  - `bert_baseline.py`: fine tunes and scores DistilBERT
  - `sample_heldout.py`: draws the stratified held-out batch with its weights
  - `score_heldout.py`: scores every model once on the held-out batch, weighted to the pool
  - `feature_importance.py`: checks which TF-IDF terms fall outside the dictionary
  - `make_figures.py`: draws the report figures
- [demo](demo): a Flask app that labels a typed bio live with the dictionary and TF-IDF
- [notebooks](notebooks): the Colab notebooks for the LLM and DistilBERT runs
  - [runs](notebooks/runs): each run's settings and hashes, with a log of the LLM, DistilBERT and feature-importance runs and their results
- [report](report): the final report (`report.tex`, `report.pdf`), its references, figures and ACL 2020 style files, and `build.sh` to rebuild the PDF
- [tests](tests): unit tests for the dictionary, folds, scoring functions and term matching
- `codebook.md`: the labeling rules for the three signals, with examples and a dated revision log. The LLM prompt is built from its "What you label" and "The three signals" sections.

### Data and Privacy

The profiles come from Psychology Today and name real mental health providers who are subjects of an audit study. To protect them, none of the raw pages, parsed tables, bios, labels, provider IDs or model predictions (which quote bio text) are in this repository. They're kept in `~/nlp-data/` and an unshared Google Drive folder. Access goes through the audit study rather than this project. What the repository does keep contains no bio text: the code, the codebook (its examples are written for it, not taken from bios), and each run's settings and hashes in `notebooks/runs`. The LLM ran through Ollama inside a Colab session, so no bio was sent to an outside AI service. The demo shows only the text a user types in and the bios used in the slides and demo are made up.

### Acknowledgments

The Psychology Today profiles were collected for a D3L audit study of mental health providers (PI: Dr. Patrick Button, Tulane University), which this project pilots.

**AI Use :** Generative AI via Claude (Anthropic) was used in the development of this project for crafting/debugging code, formatting, stylization of the demo/slides, and to develop visualizations. All methodological decisions, hand-coding, written materials, and analysis were done on my own. All AI-assisted tasks have been reviewed and verified for accuracy and functionality.
