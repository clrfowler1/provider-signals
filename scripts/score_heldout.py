"""Scores every model on the held out batch 3 and reweights back to the whole pool.

Usage (from the repo folder) :
    python scripts/score_heldout.py ~/nlp-data/parsed/labeled_batch3.csv ~/nlp-data/parsed/labeling_sheet_batch3_strata.csv ~/nlp-data/results/heldout_bert --train ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv --llm "LLM v2=~/nlp-data/results/llm_test/llm_gemma3-12b-v2_0shot_test.csv" "DistilBERT=~/nlp-data/results/bert/bert_distilbert-base-uncased_test.csv"

Options : --boot for bootstrap rounds (default 2000), --seed (default 2026). Run with --help for the full list.

Inputs :
1) TEST_LABELS : batch 3 labels from merge_labels.py (labeled_batch3.csv), every bio must be labeled
2) STRATA : the strata file sample_heldout.py wrote (labeling_sheet_batch3_strata.csv)
3) --train : the labeled batches the TF-IDF model is trained on (batches 1 and 2)
4) --llm : predictions on batch 3 as NAME=PATH (LLM from llm_baseline.py run --test, DistilBERT from bert_baseline.py test)
    -NAME sets the name shown in the tables

Models :
    -Dict. = the frozen dictionary from baselines.py, run on the batch 3 texts
    -TF-IDF = the same TF-IDF + L1 logistic regression as baselines.py cv, trained once on all of --train
    -others = read from the --llm files

What This Script Does :
1) reads the training labels from batches 1 and 2 and the batch 3 labels

2) reads the strata file and checks to make sure it has the batch 3 bios only and that batch 3 files were not used in training

3) collects each model's predictions for batch 3 (dictionary, TF-IDF, and LLM)

4) scores each model in 2 ways : "population" (each bio weights by its stratum) and "sample" (each batch 3 bio counts equally)

5) bootstraps 95% confidence intervals, resampling within each stratum

6) counts the positives each model catches (per stratum) and estimates how common each signal is

7) writes 6 files and prints the tables to store the results
"""

import argparse
import json
import subprocess       #gets the current commit from git for the record
from datetime import datetime, timezone     #timestamps the runs
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import SIGNALS, dict_frame, tfidf_oof

STRATA = ["dict_hit", "tag_no_dict", "rest"]        #the order displayed in the tables

#reads label files from merge_labels.py into 1 table (provider_id, 3 classification labels)
def read_labels(paths):
    df = pd.concat([pd.read_csv(p, dtype={s: "string" for s in SIGNALS} | {"provider_id": str}) for p in paths],
                   ignore_index=True)
    df = df.drop_duplicates("provider_id", keep="last").reset_index(drop=True)
    for s in SIGNALS:
        df[s] = pd.to_numeric(df[s].str.strip(), errors="coerce")
    df["text"] = df["text"].fillna("")
    return df

#trains the TF-IDF model on all training bios and predicts batch 3
def tfidf_predict(train, test, seed):
    texts = np.concatenate([train["text"].to_numpy(), test["text"].to_numpy()])
    Y = np.vstack([train[SIGNALS].to_numpy(), np.zeros((len(test), len(SIGNALS)), dtype=int)])
    tr, te = np.arange(len(train)), np.arange(len(train), len(texts))
    return tfidf_oof(texts, Y, [(tr, te)], seed)[te]

#reads an --llm file, sets the name for the table, puts answers in batch 3's order, and tracks any unreadable answers
def read_llm(spec, test_ids):
    name, path = spec.split("=", 1) if "=" in spec else (None, spec)
    path = Path(path).expanduser()
    if name is None:
        name = "LLM-" + path.stem.removeprefix("llm_").removesuffix("_test")
    pred = pd.read_csv(path, dtype={"provider_id": str}).drop_duplicates("provider_id", keep="last")
    pred = pred.set_index("provider_id")
    missing = int((~pd.Index(test_ids).isin(pred.index)).sum())
    if missing:
        raise SystemExit(f"{path.name}: no prediction for {missing} batch 3 bios. Finish the LLM run first.")
    pred = pred.loc[test_ids]
    failed = int((pred["parsed"] == 0).sum()) if "parsed" in pred else 0
    return name, pred[SIGNALS].fillna(0).astype(int).to_numpy(), failed

#precision, recall, F1 with each bio counts w times (w = stratum weight for population or 1 for unweighted (sample))
def prf_w(y, p, w):
    tp = np.sum(w * ((y == 1) & (p == 1)))
    fp = np.sum(w * ((y == 0) & (p == 1)))
    fn = np.sum(w * ((y == 1) & (p == 0)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1

#computes every score for every model, signal, and weighting (population/sample)
#also computes weighted prevalence to estimate signal presence in whole population
def scores(Y, preds, w):
    out = {}
    for weighting, ww in [("population", w), ("sample", np.ones_like(w))]:
        for m, P in preds.items():
            f1s = []
            for j, s in enumerate(SIGNALS):
                out[(m, s, weighting)] = prf_w(Y[:, j], P[:, j], ww)
                f1s.append(out[(m, s, weighting)][2])
            out[(m, "macro", weighting)] = (np.nan, np.nan, float(np.mean(f1s)))
    prev = {("Hand Labels", s): np.sum(w * Y[:, j]) / np.sum(w) for j, s in enumerate(SIGNALS)}
    prev |= {(m, s): np.sum(w * P[:, j]) / np.sum(w) for m, P in preds.items() for j, s in enumerate(SIGNALS)}
    return out, prev

#gets current git commit ID for run record
def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None

#reads arguments :
#   test_labels  labeled_batch3.csv from merge_labels.py
#   strata       labeling_sheet_batch3_strata.csv from sample_heldout.py
#   out_dir      folder for the six output files (created if missing)
#   --train      the label files the TF-IDF model learns from (batches 1 and 2)
#   --llm        one or more LLM answer files, each optionally "NAME=PATH"
#   --boot       number of bootstrap resamples for the intervals
#   --seed       seed for the bootstrap and for TF-IDF's internal cross-validation
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test_labels")
    ap.add_argument("strata")
    ap.add_argument("out_dir")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--llm", nargs="*", default=[])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

#reads the training labels and keeps fully-labeled bios only
    train = read_labels(args.train)
    train = train[train[SIGNALS].notna().all(axis=1)].reset_index(drop=True)
    train[SIGNALS] = train[SIGNALS].astype(int)

    #reads batch 3 signals
    test = read_labels([args.test_labels])
    blank = int(test[SIGNALS].isna().any(axis=1).sum())
    if blank:
        raise SystemExit(f"{blank} batch 3 bios have a blank label. Finish labeling and merge again.")
    test[SIGNALS] = test[SIGNALS].astype(int)

    #reads the strata file and checks 3 requirements : 
        #1) file has only the batch 3 bios
        #2) no batch 3 bios are in the training files
        #3) no provider groups is in both sets
    strata = pd.read_csv(args.strata, dtype={"provider_id": str}).set_index("provider_id")
    if set(strata.index) != set(test["provider_id"]):
        raise SystemExit("The strata file and the batch 3 labels don't hold the same provider_ids.")
    if set(train["provider_id"]) & set(test["provider_id"]):
        raise SystemExit("Some batch 3 bios are also in the training files.")
    shared = set(train["group_id"].astype(str)) & set(test["group_id"].astype(str))
    if shared:
        print(f"WARNING: {len(shared)} provider groups appear in both the training files and batch 3.")

    #attaches each bio's stratum and weight and stores the numbers needed for scoring
    test = test.join(strata[["stratum", "weight"]], on="provider_id")
    w = test["weight"].to_numpy(float)
    st = test["stratum"].to_numpy()
    Y = test[SIGNALS].to_numpy()
    ids = test["provider_id"].tolist()

    #each model's predictions for batch 3
    preds = {"Dict.": dict_frame(test["text"])[SIGNALS].to_numpy(),
             "TF-IDF": tfidf_predict(train, test, args.seed)}
    failed = {}
    for spec in args.llm:
        name, P, nfail = read_llm(spec, ids)
        preds[name], failed[name] = P, nfail
    outside = int(preds["Dict."][st != "dict_hit"].sum())
    if outside:
        print(f"WARNING: the dictionary fires {outside} times outside dict_hit; the batch 3 text may not match "
              "the text the strata were built from.")

    point, prev = scores(Y, preds, w)

    #bootstrap for 95% CI's -> samples draw with replacement within each stratum, keeps weights, and recalculates every score
    rng = np.random.default_rng(args.seed)
    groups = test["group_id"].astype(str).to_numpy()
    by_stratum = []
    for s in np.unique(st):
        rows = np.flatnonzero(st == s)
        by_stratum.append({g: rows[groups[rows] == g] for g in np.unique(groups[rows])})
    boot_f1, boot_prev = {k: [] for k in point}, {k: [] for k in prev}
    for _ in range(args.boot):
        idx = np.concatenate([np.concatenate([d[g] for g in rng.choice(list(d), len(d), replace=True)])
                              for d in by_stratum])
        b, bp = scores(Y[idx], {m: P[idx] for m, P in preds.items()}, w[idx])
        for k in point:
            boot_f1[k].append(b[k][2])
        for k in prev:
            boot_prev[k].append(bp[k])

    #1 row per model, signal, and weighting -> for each, stores precision, recall, F1, and 95% CI's for the F1's
    rows = []
    for (m, s, weighting), (p, r, f) in point.items():
        lo, hi = np.percentile(boot_f1[(m, s, weighting)], [2.5, 97.5])
        rows.append({"model": m, "signal": s, "weighting": weighting, "n": len(test),
                     "positives": int(Y[:, SIGNALS.index(s)].sum()) if s in SIGNALS else np.nan,
                     "precision": p, "recall": r, "f1": f, "f1_lo": lo, "f1_hi": hi})
    res = pd.DataFrame(rows)

    #for each stratum and signal -> stores how many bio's, the weight of the stratum, count of positives, 
    #and positives caught/false positives for each model
    strat_rows = []
    for s in STRATA:
        m_rows = st == s
        for j, sig in enumerate(SIGNALS):
            row = {"stratum": s, "n": int(m_rows.sum()), "weight": float(w[m_rows][0]) if m_rows.any() else np.nan,
                   "signal": sig, "positives": int(Y[m_rows, j].sum())}
            for m, P in preds.items():
                row[f"{m} caught"] = int(((Y[m_rows, j] == 1) & (P[m_rows, j] == 1)).sum())
                row[f"{m} false pos"] = int(((Y[m_rows, j] == 0) & (P[m_rows, j] == 1)).sum())
            strat_rows.append(row)
    strat = pd.DataFrame(strat_rows)

    #weighted prevalence table using bootstrap intervals from hand labels and each model
    prev_rows = []
    for (who, s), v in prev.items():
        lo, hi = np.percentile(boot_prev[(who, s)], [2.5, 97.5])
        prev_rows.append({"source": who, "signal": s, "prevalence": v, "lo": lo, "hi": hi})
    prevalence = pd.DataFrame(prev_rows)

    #writes the output files
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv(out / "heldout_results.csv", index=False)
    strat.to_csv(out / "heldout_by_stratum.csv", index=False)
    prevalence.round(4).to_csv(out / "heldout_prevalence.csv", index=False)
    pred_df = test[["provider_id", "stratum", "weight"] + SIGNALS].copy()
    for m, P in preds.items():
        for j, s in enumerate(SIGNALS):
            pred_df[f"{m}_{s}"] = P[:, j]
    pred_df.to_csv(out / "heldout_predictions.csv", index=False)

    #writes the population weighted scores in LaTeX rows 
    names = {"lgbtq_affirming": "LGBTQ-aff.", "trans_specific": "Trans-spec.",
             "sliding_scale": "Sliding", "macro": "Macro"}
    pop = res[res.weighting == "population"]
    lines = []
    for s in SIGNALS + ["macro"]:
        for i, m in enumerate(preds):
            r = pop[(pop.signal == s) & (pop.model == m)].iloc[0]
            label = names[s] if i == 0 else ""
            if s == "macro":
                lines.append(f"{label} & {m} & & & {r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
            else:
                lines.append(f"{label} & {m} & {r.precision:.2f} & {r.recall:.2f} & "
                             f"{r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
        if s == SIGNALS[-1]:
            lines.append("\\midrule")
    (out / "heldout_table_rows.tex").write_text("\n".join(lines) + "\n")

    #writes the heldout_run_info.json (which files used, bio count, bootstrap settings, code's git commit, unreadable LLM answers, timestamps)
    info = {"test_labels": Path(args.test_labels).name, "strata": Path(args.strata).name,
            "train": [Path(p).name for p in args.train], "llm": args.llm, "n_test": len(test),
            "n_train": len(train), "boot": args.boot, "seed": args.seed, "code_commit": git_commit(),
            "llm_unreadable_answers": failed,
            "run": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "heldout_run_info.json").write_text(json.dumps(info, indent=2))

    #prints the tables
    counts = ", ".join(f"{s} {int((st == s).sum())}" for s in STRATA)
    print(f"Batch 3: {len(test)} bios ({counts}). TF-IDF trained on {len(train)} bios.")
    print("\nWeighted to the whole pool (population):")
    print(pop.drop(columns=["weighting", "n"]).round(2).to_string(index=False))
    print("\nF1 counting the batch 3 bios equally (sample):")
    smp = res[res.weighting == "sample"].pivot(index="model", columns="signal", values="f1")
    print(smp[SIGNALS + ["macro"]].round(2).to_string())
    print("\nBy stratum (positives, and how many each model caught):")
    cols = ["stratum", "signal", "positives"] + [f"{m} caught" for m in preds]
    print(strat[cols].to_string(index=False))
    print("\nWeighted prevalence in the pool:")
    print(prevalence.pivot(index="source", columns="signal", values="prevalence")[SIGNALS].round(3).to_string())
    for m, n in failed.items():
        if n:
            print(f"\n{m}: {n} answers couldn't be read and were scored as all 0")
    print(f"\nWrote heldout_results.csv, heldout_by_stratum.csv, heldout_prevalence.csv, "
          f"heldout_predictions.csv, heldout_table_rows.tex and heldout_run_info.json to {out}")


if __name__ == "__main__":
    main()