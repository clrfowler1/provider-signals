"""Keyword dictionary + TF-IDF logistic regression baselines.

Usage (from the repo folder) :
    python scripts/baselines.py prevalence ~/nlp-data/parsed/profiles.csv ~/nlp-data/results/prevalence --text all
    python scripts/baselines.py sample ~/nlp-data/parsed/profiles.csv ~/nlp-data/parsed --text all
    python scripts/baselines.py cv ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv ~/nlp-data/results/cv

Options :
    -prevalence and sample : --text bio or all (bio only, or bio + other statements; default bio)
    -sample : --n (default 100), --per-signal (default 12), --broad (default 25), --min-words (default 20),
    --seed (default 2026), --exclude (files already labeled, so they aren't drawn again), --name (default labeling_sheet)
    -cv : --folds (default 5), --boot (default 1000), --seed (default 2026)
    Run with --help for the full list.

What This Script Does :
Shared pieces at the top = the 3 signal names, the keyword dictionary and its negation check, the looser broad
terms (used only for sampling), and get_text(), which builds either the bio or bio + other statements.

1) prevalence : runs the dictionary over every bio in profiles.csv and compares it with the checkbox tags
    -writes prevalence.csv, dict_predictions_all.csv, table1_rows.tex (Table 1)

2) sample : draws bios to label in strata (dictionary hits per signal, rarest first; then BROAD-only hits; then random)
    -shuffles them and writes a blank sheet (.csv + formatted .xlsx) plus a separate strata file, so you label blind

3) cv : combines label files, builds grouped stratified folds, gets out-of-fold predictions from the dictionary and
from TF-IDF + L1 logistic regression, and scores F1 per signal and macro with cluster-bootstrap CIs
    -writes cv_results.csv, oof_predictions.csv, table2_rows.tex (Table 2)
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer     #turns text into TF-IDF word and two-word features
import warnings

from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.metrics import precision_recall_fscore_support     #for accuracy etc measures
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold    #CV that keeps each group in 1 fold

#Setup the 3 signals of interest and their corresponding tags

SIGNALS = ["lgbtq_affirming", "trans_specific", "sliding_scale"]
TAGS = {"lgbtq_affirming": "tag_lgbtq", "trans_specific": "tag_trans",
        "sliding_scale": "tag_sliding_scale"}


#Keyword dictionary version 1. Build from my codebook and my read through of the hand-labeled bios
#Words/phrases deliberately left out because they are too ambiguous : "affirming" alone,
# "transition(s)" alone (life transitions), "inclusive", "all are welcome", "affordable".

PATTERNS = {
    "lgbtq_affirming": [
        r"\blgbt\w*\+?", r"\bqueer\b", r"\bgay\b", r"\blesbians?\b", r"\bbisexual\w*",
        r"\bpansexual\w*", r"\bsame[- ]sex\b", r"\bsexual minorit\w*",
        r"\bsexual orientation\b", r"\bcoming out\b", r"\bsgm\b",
    ],
    "trans_specific": [
        r"\btransgender\b", r"\btrans\b(?!-?(?:action|fer|ition|late|form|parent|port|cend))",
        r"\bnon-?binary\b", r"\bgender[- ]affirming\b", r"\bgender identit\w*",
        r"\bgender dysphoria\b", r"\bgender[- ](?:expansive|diverse|non-?conforming|fluid|queer)\b",
        r"\bgenderqueer\b", r"\bgender transition\b", r"\bwpath\b",
        r"\b(?:letters?|assessments?) (?:of support )?for (?:gender|hormone|surgery|top surgery)",
    ],
    "sliding_scale": [
        r"\bsliding[- ]scale\b", r"\breduced[- ](?:fee|rate|cost)s?\b", r"\blow[- ](?:cost|fee)\b",
        r"\bpro[- ]bono\b", r"\bincome[- ]based\b", r"\bbased on (?:your )?income\b",
        r"\bdiscounted (?:rate|fee|session)s?\b", r"\bfinancial hardship\b",
    ],
}

#Compiles every pattern once (ignores case), so it compiles much faster
#Negation words to watch out for and the window of preceding words to consider when determining if a signal is negated (set to 3)

COMPILED = {s: [re.compile(p, re.I) for p in pats] for s, pats in PATTERNS.items()}
NEGATIONS = {"not", "no", "never", "without", "don't", "dont", "doesn't", "doesnt",
             "cannot", "can't", "cant", "unable", "nor"}
NEG_WINDOW = 3 

#Tests negations. If a negated case is found, returns True
#curly apostrophes are straightened first so "don’t" counts the same as "don't"
def negated(text, start):
    before = re.findall(r"[\w']+", text[:start].lower().replace("\u2019", "'"))[-NEG_WINDOW:]
    return any(w in NEGATIONS or w.endswith("n't") for w in before)




#Runs the signal dictionary on one case and returns {signal: 0/1}
#For each signal, it goes through every case and returns 1 when it finds one that is not negated
def dict_predict(text):
    text = text if isinstance(text, str) else ""
    out = {}
    for s, pats in COMPILED.items():
        out[s] = int(any(not negated(text, m.start())
                         for p in pats for m in p.finditer(text)))
    if out["trans_specific"]:   #codebook rule: trans = 1 means lgbtq = 1
        out["lgbtq_affirming"] = 1
    return out

#For every bio, return a row that predicts 0/1 for each signal
def dict_frame(bios):
    return pd.DataFrame([dict_predict(b) for b in bios], index=bios.index)


#Broader terms that vaguely point to one or more signals, but are not used to definitively classify
BROAD = re.compile(
    r"affirm|inclusiv|identit|gender|sexualit|orientation|pronoun|marginali[sz]|"
    r"divers|all (?:people|clients|backgrounds|walks|bodies)|afford|\bfees?\b|"
    r"\bcost|income", re.I)

#Returns the tet to classify for each provider (either just the bio or the bio + other free response text)
def get_text(df, mode):
    bio = df["bio"].fillna("")
    if mode == "all" and "other_statements" in df:
        other = df["other_statements"].fillna("").str.replace(" || ", "\n", regex=False)
        return (bio + "\n" + other).str.strip()
    return bio



#Step #1 : Prevalence of Signals (Table 1)
#For every provider with a bio, compares how often the dict finds each signal in the text with 
#how often the provider marked the correponding checkbox

#Reads profiles.csv and keeps provides with bio text, runs dictionary on each text, prints the text it used
def cmd_prevalence(args):
    df = pd.read_csv(args.profiles)
    df = df[df["bio_words"] > 0].copy()
    preds = dict_frame(get_text(df, args.text))
    print(f"Text used: {'bio + other provider statements' if args.text == 'all' else 'bio only'}")
    rows = []
    for s in SIGNALS:
        tag = pd.to_numeric(df[TAGS[s]], errors="coerce")
        tagged = tag == 1
        rows.append({
            "signal": s,
            "n_bios": len(df),
            "bio_match_pct": 100 * preds[s].mean(),
            "tagged_pct": 100 * tagged.mean(),
            "tagged_and_bio_pct_of_tagged": 100 * preds.loc[tagged, s].mean() if tagged.any() else np.nan,
            "bio_but_untagged_pct_of_bio": 100 * (tag[preds[s] == 1] == 0).mean() if preds[s].any() else np.nan,
            "tag_missing_pct": 100 * tag.isna().mean(),
        })
    res = pd.DataFrame(rows)
    out = Path(args.out_dir)    #writes to OUT_DICT
    res.round(1).to_csv(out / "prevalence.csv", index=False)    #results for Table 1
    pd.concat([df[["provider_id", "group_id"]], preds.add_prefix("dict_")], axis=1) \
        .to_csv(out / "dict_predictions_all.csv", index=False)      #tracks provider ID, group affiliation, and 0/1 dict flags
    names = {"lgbtq_affirming": "LGBTQ-affirming", "trans_specific": "Trans-specific",
             "sliding_scale": "Sliding scale"}                               #LaTeX formatting for Table 1 results
    tex = "\n".join(f"{names[r.signal]} & {r.bio_match_pct:.1f}\\% & {r.tagged_pct:.1f}\\% & "
                    f"{r.tagged_and_bio_pct_of_tagged:.1f}\\% \\\\" for r in res.itertuples())
    (out / "table1_rows.tex").write_text(tex + "\n")
    print(res.round(1).to_string(index=False))
    print(f"\nTable 1 rows written to {out / 'table1_rows.tex'}")



#Step #2 : Sampling for Hand Labeling 

#opens label file and returns the set of provider IDs (cleaned strings)
def read_ids(path):
    t = pd.read_excel(path, dtype=str) if str(path).lower().endswith((".xlsx", ".xls")) else pd.read_csv(path, dtype=str)
    return set(t["provider_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True))

#Draws bios to label and writes to blank labeling sheet (and a separate folder to record why each bio was picked)
#I am blind to the reasoning while hand labeling the bios

def cmd_sample(args):
    df = pd.read_csv(args.profiles, dtype={"provider_id": str})
    df = df[df["bio_words"] >= args.min_words].copy()       #keeps bios only if they reach the min_words requirement (default = 20 words)
    if args.exclude:
        done = set().union(*(read_ids(p) for p in args.exclude))
        hit = df["provider_id"].isin(done)
        #excluding labeled bios/anyone sharing their bio text or group so no copy of a labeled bio can come back 
        #in a later batch.
        drop = hit | df["bio_hash"].isin(df.loc[hit, "bio_hash"]) | df["group_id"].isin(df.loc[hit, "group_id"])
        print(f"Excluding {int(hit.sum())} already-labeled bios ({int(drop.sum())} profiles incl. copies and same-group profiles).")
        df = df[~drop]
        #one row per distinct bio text
    df = df.drop_duplicates("bio_hash").copy()
    df["text"] = get_text(df, args.text)        #builds each bio's text and runs the signal dictionary on it
    preds = dict_frame(df["text"])
    any_dict = preds.sum(axis=1) > 0        ##any_dict means at least one signal was found
    broad = df["text"].str.contains(BROAD) & ~any_dict      #broad = a match from the broad/vague terms    
    rng = np.random.default_rng(args.seed)      #keep seed the same from run to run
    taken, stratum = [], {}

    #Drops bios already picked from the pool
    def take(pool, k, label):   #draw k of the rest randomly  
        pool = [i for i in pool if i not in stratum]
        k = min(k, len(pool))
        for i in rng.choice(pool, k, replace=False) if k else []:   #adds the k new selections to taken
            stratum[i] = label      #which signal was found
            taken.append(i)
        return k

    #Stores the bios drawn -> 3 steps
    #Step 1 : starting with rarest signal, draw up to --per_signal bios flagged by the dictionary
    #Step 2 : repeat with up to --broad bios for the broad terms
    #Step 3 : finish sample with random draws (up to --n)

    counts = {}
    for s in sorted(SIGNALS, key=lambda s: preds[s].sum()):  #rarest signal first
        counts["dict_" + s] = take(list(df.index[preds[s] == 1]), args.per_signal, "dict_" + s)
    counts["broad"] = take(list(df.index[broad]), args.broad, "broad")
    counts["random"] = take(list(df.index), args.n - len(taken), "random")
    picked = np.array(taken)
    rng.shuffle(picked) #Shuffles the picks so each signal case isn't grouped together

    #Build the labeling sheet -> provider ID, group ID, text, 3 cols for labels, 3 cols for rationale, 1 col for notes
    sheet = df.loc[picked, ["provider_id", "group_id", "text"]].reset_index(drop=True)
    for s in SIGNALS:
        sheet[s] = ""
    for s in SIGNALS:
        sheet["rationale_" + s] = ""
    sheet["notes"] = ""
    out = Path(args.out_dir)
    sheet.to_csv(out / f"{args.name}.csv", index=False)     #.csv for documentation purposes
    write_labeling_workbook(sheet, out / f"{args.name}.xlsx")   #.xlsx for me to actually label
    #Strata go in a separate file so I label without knowing why a bio was picked.
    pop = {f"dict_{s}": preds[s].mean() for s in SIGNALS}
    pop.update({"broad": broad.mean(), "random": 1.0})
    strata = pd.DataFrame({"provider_id": df.loc[picked, "provider_id"].values,
                           "stratum": [stratum[i] for i in picked]})
    strata["stratum_share_of_population"] = strata["stratum"].map(pop)      #adds each stratum's share of the whole pool (saved to the strata .csv below)
    strata_name = "sample_strata.csv" if args.name == "labeling_sheet" else f"{args.name}_strata.csv"
    strata.to_csv(out / strata_name, index=False)
    #prints which text was used, how many bios came from each stratum, where the files are
    print(f"Text used: {'bio + other provider statements' if args.text == 'all' else 'bio only'}")
    print(f"Wrote {len(sheet)} bios: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"  label in:   {out / (args.name + '.xlsx')}  (formatted for Excel)")
    print(f"  clean copy: {out / (args.name + '.csv')}  (keep untouched; merge_labels.py uses it)")

#Writes the .xlsx sheet (for hand labels) with all the necessary formatting
def write_labeling_workbook(sheet, path):
    #imports here so code (steps 1 and 3) can still run if user does not have openyxl
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        sheet.to_excel(w, index=False, sheet_name="label")
        ws = w.sheets["label"]
        widths = {"provider_id": 12, "group_id": 9, "text": 95, "notes": 30}
        for j, col in enumerate(sheet.columns, start=1):
            letter = get_column_letter(j)
            ws.column_dimensions[letter].width = widths.get(col, 9 if col in SIGNALS else 35)
            ws.cell(row=1, column=j).font = Font(bold=True)
        for row in ws.iter_rows(min_row=1, max_row=len(sheet) + 1):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
        ws.add_data_validation(dv)
        for s in SIGNALS:
            letter = get_column_letter(list(sheet.columns).index(s) + 1)
            dv.add(f"{letter}2:{letter}{len(sheet) + 1}")


#Step 3 : Cross Validation

#Returns the folds as a list of (training rows, test rows) pairs
#Caps k at the number of groups
#Flexibility between StratifiedGroupKFold and GroupKFold            
def make_folds(y_strat, groups, k, seed):
    k = min(k, len(np.unique(groups)))
    try:
        return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                    .split(np.zeros(len(groups)), y_strat, groups))
    except ValueError:
        return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), y_strat, groups))

#Returns out-of-fold predictions -> every bio gets a 0/1 per signal from a model that did not see it
#OOF initialized to all 0's. For each fold : 
    #1) fits TF-IDF on the training bios, turns training/test bios into features
    #2) fits a classifier on training rows to predict testing rows for each signal
def tfidf_oof(texts, Y, folds, seed):
    oof = np.zeros_like(Y)
    #TF-IDF features (single/two word phrases) -> must appear in at least 2 bios with log scaled counts
    for tr, te in folds:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(texts[tr])
        Xte = vec.transform(texts[te])
        #Loops over all signals (j)
        for j in range(Y.shape[1]):
            if len(np.unique(Y[tr, j])) < 2:  #no positives in this training fold
                oof[te, j] = Y[tr, j][0] if len(Y[tr, j]) else 0
                continue
            #With about 100 bios and thousands of TF-IDF features, the default L2 penalty predicts almost no positives.
            #So, L1 penalty is used to keep a handful of terms, with its strength is chosen by 3-fold CV inside the training fold only.
            if Y[tr, j].sum() >= 3:
                #Tries different C values (smaller = larger penalty, fewer terms kept) and keeps the one with the highest F1
                clf = LogisticRegressionCV(Cs=[0.1, 1, 10, 100], penalty="l1", solver="liblinear",
                                           cv=3, scoring="f1", class_weight="balanced", max_iter=5000,
                                           random_state=seed)     #random_state=seed so results are the same every run
            else:
                clf = LogisticRegression(penalty="l1", solver="liblinear", C=10, class_weight="balanced",
                                         random_state=seed)
            clf.fit(Xtr, Y[tr, j])
            oof[te, j] = clf.predict(Xte)
    return oof

#Returns precision, recall, F1 for the class
def prf(y, p):
    P, R, F, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return P, R, F

#Returns 95% confidence intervals for each signal's F1 and the macro F1
#B = how many times samples drawn with replacement -> CI is from 2.5th to 97.5th percentile of the B draws
def cluster_bootstrap(Y, preds, groups, B, seed):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)    #the distinct group IDs
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}   #per group, rows of its bios
    f1s = np.zeros((B, Y.shape[1] + 1))     #empty B x 4 array -> for the 3 signals + macro score
    #for each round, draw the groups, collect their rows, score each signal, store the 3 F1's and their means
    for b in range(B):
        draw = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in draw])
        per = [prf(Y[idx, j], preds[idx, j])[2] for j in range(Y.shape[1])]
        f1s[b] = per + [np.mean(per)]
    return np.percentile(f1s, [2.5, 97.5], axis=0)  #returns a 2 x 4 array -> lower bounds in first row, upper bounds in second

#CV : Table 2
#Scores both baselines on the labeled bios with grouped CV and bootstrapped CIs
def cmd_cv(args):   #reads every label file and stacks them into 1 table
    df = pd.concat([pd.read_csv(p, dtype={s: "string" for s in SIGNALS} | {"provider_id": str}) for p in args.labels],
                   ignore_index=True)
    if len(args.labels) > 1:    #if more than 1 file, keep 1 row / provider and print the total
        df = df.drop_duplicates("provider_id", keep="last")
        print(f"Combined {len(args.labels)} label files: {len(df)} bios")
    for s in SIGNALS:   #turns each label col into numbers
        df[s] = pd.to_numeric(df[s].str.strip(), errors="coerce")
    done = df[SIGNALS].notna().all(axis=1)  #drops NAs
    df = df[done].reset_index(drop=True)
    if len(df) < 20:    #stops if less than 20 are left
        raise SystemExit(f"Only {len(df)} fully labeled rows -- label more before running cv.")
    Y = df[SIGNALS].astype(int).to_numpy()      #Y = labels as an n x 3 array of 0/1
    groups = df["group_id"].to_numpy()      #groups = each bio's group_id
    textcol = "text" if "text" in df else "bio"     #text = the text each bio was labeled on
    df[textcol] = df[textcol].fillna("")
    texts = df[textcol].to_numpy()
    rarest = int(np.argmin(Y.sum(axis=0)))      #finds signal with fewest positives and builds the folds by strata
    folds = make_folds(Y[:, rarest], groups, args.folds, args.seed)

    #Predictions for each bio from both baselines
    #no training for dictionary, but TF-IDF predictions are out-of-fold
    preds = {
        "Dict.": dict_frame(df[textcol])[SIGNALS].to_numpy(),
        "TF-IDF": tfidf_oof(texts, Y, folds, args.seed),
    }
    rows = []       #for each model, store boostrap CIs, and a row of results per signal (n, positives, precision, recall, F1, CI)
                    #plus one macro row (mean F1 and its CI)
    for model, P in preds.items():
        ci = cluster_bootstrap(Y, P, groups, args.boot, args.seed)
        per_f1 = []
        for j, s in enumerate(SIGNALS):
            p, r, f = prf(Y[:, j], P[:, j])
            per_f1.append(f)
            rows.append({"model": model, "signal": s, "n": len(df), "positives": int(Y[:, j].sum()),
                         "precision": p, "recall": r, "f1": f, "f1_lo": ci[0, j], "f1_hi": ci[1, j]})
        rows.append({"model": model, "signal": "macro", "n": len(df), "positives": np.nan,
                     "precision": np.nan, "recall": np.nan, "f1": np.mean(per_f1),
                     "f1_lo": ci[0, -1], "f1_hi": ci[1, -1]})
    res = pd.DataFrame(rows)        #collects rows into results table and saves as cv_results.csv
    out = Path(args.out_dir)
    res.round(3).to_csv(out / "cv_results.csv", index=False)

    #out-of-fold predictions for reading errors -> each bio's ID, text, and true labels with one col per model and signal
    err = df[["provider_id", textcol] + SIGNALS].copy()
    for model, P in preds.items():
        for j, s in enumerate(SIGNALS):
            err[f"{model}_{s}"] = P[:, j]
    err.to_csv(out / "oof_predictions.csv", index=False)    #returns specific prediction to oof_predictions.csv (ex: TF-IDF_trans_specific)

    #LaTeX for building Table 2 from Milestone Report
    names = {"lgbtq_affirming": "LGBTQ-aff.", "trans_specific": "Trans-spec.",
             "sliding_scale": "Sliding", "macro": "Macro"}
    lines = []
    for s in SIGNALS + ["macro"]:
        for k, model in enumerate(preds):
            r = res[(res.signal == s) & (res.model == model)].iloc[0]
            label = names[s] if k == 0 else ""
            if s == "macro":
                lines.append(f"{label} & {model} & & & {r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
            else:
                lines.append(f"{label} & {model} & {r.precision:.2f} & {r.recall:.2f} & "
                             f"{r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
        if s == SIGNALS[-1]:
            lines.append("\\midrule")
    (out / "table2_rows.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(df)} labeled bios, {len(np.unique(groups))} groups, {len(folds)} folds; "      #prints summary line and where the LaTeX went
          f"positives: " + ", ".join(f"{s}={int(Y[:, j].sum())}" for j, s in enumerate(SIGNALS)))
    print(res.round(2).to_string(index=False))
    print(f"\nTable 2 rows written to {out / 'table2_rows.tex'}")

#Sets up the 3 subcommands (prevalence, sample, cv) and their options
#Creates OUT_DIR
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prevalence")
    p1.add_argument("profiles")
    p1.add_argument("out_dir")
    p1.add_argument("--text", choices=["bio", "all"], default="bio")
    p2 = sub.add_parser("sample")
    p2.add_argument("profiles")
    p2.add_argument("out_dir")
    p2.add_argument("--text", choices=["bio", "all"], default="bio")
    p2.add_argument("--n", type=int, default=100)
    p2.add_argument("--per-signal", type=int, default=12)
    p2.add_argument("--broad", type=int, default=25)
    p2.add_argument("--min-words", type=int, default=20)
    p2.add_argument("--seed", type=int, default=2026)
    p2.add_argument("--exclude", nargs="*", default=[],
                    help="label files (csv or xlsx) whose provider_ids should not be drawn again")
    p2.add_argument("--name", default="labeling_sheet", help="base name for the output files")
    p3 = sub.add_parser("cv")
    p3.add_argument("labels", nargs="+", help="one or more labeled files; they are combined")
    p3.add_argument("out_dir")
    p3.add_argument("--folds", type=int, default=5)
    p3.add_argument("--boot", type=int, default=1000)
    p3.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    {"prevalence": cmd_prevalence, "sample": cmd_sample, "cv": cmd_cv}[args.cmd](args)


if __name__ == "__main__":
    main()