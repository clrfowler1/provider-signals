"""Finds which terms the TF-IDF model relies on and checks whether the frozen dictionary already covers them.

Usage (from the repo folder) :
    python scripts/feature_importance.py ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv ~/nlp-data/results/features

Options : --top for how many terms per signal go in the .tex table (default 20), --min-groups (default 3),
--seed (default 2026). Run with --help for the full list.

What This Script Does :
1) Training : fits the same TF-IDF + L1 logistic regression as baselines.py on all 300 labeled bios
    -label files have to go in the same order as score_heldout.py --train so it's the same model scored on batch 3
    -keeps every term with a nonzero weight for each signal

2) Coverage : for each kept term, counts the bios/groups that contain it and how often it sits inside a dictionary match
    -for LGBTQ, both LGBTQ and trans patterns count (dictionary sets LGBTQ = 1 whenever trans = 1)
    -a term is "covered" if at least half of its occurrences are inside a dictionary match

3) Outputs (keep outside the repo) :
    -feature_importance.csv -> every kept term with counts and coverage
    -feature_importance_rows.tex -> top terms toward yes per signal, only terms found in at least --min-groups groups
    -feature_importance_run_info.json -> settings, git commit, and summary per signal

Note : outputs and printed summary only include terms, never bio text or provider IDs
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

#import signal names and the frozen dictionary patterns from baselines
#import label loader and git commit function from score_heldout (same loader -> same model as batch 3)
from baselines import COMPILED, SIGNALS
from score_heldout import git_commit, read_labels

#same rule TfidfVectorizer uses to split text into words (2+ letters/digits)
TOKEN = re.compile(r"(?u)\b\w\w+\b")
SHORT = {"lgbtq_affirming": "LGBTQ", "trans_specific": "Trans", "sliding_scale": "Sliding"}    #names in the .tex table
#patterns that make the dictionary say yes for each signal -> LGBTQ includes trans patterns
DICT_PATTERNS = {
    "lgbtq_affirming": COMPILED["lgbtq_affirming"] + COMPILED["trans_specific"],
    "trans_specific": COMPILED["trans_specific"],
    "sliding_scale": COMPILED["sliding_scale"],
}


#TF-IDF classifier from baselines tfidf_oof (same settings), fit once on all labeled bios
#C chosen by 3-fold CV, or C = 10 if a signal has fewer than 3 positives
def fit_model(X, y, seed):
    if y.sum() >= 3:
        clf = LogisticRegressionCV(Cs=[0.1, 1, 10, 100], penalty="l1", solver="liblinear", cv=3,
                                   scoring="f1", class_weight="balanced", max_iter=5000, random_state=seed)
    else:
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=10, class_weight="balanced",
                                 random_state=seed)
    return clf.fit(X, y)


#lists every word and word pair in a bio (lowercased, same as the vectorizer) with where each starts and ends
def term_spans(text):
    toks = [(m.group().lower(), m.start(), m.end()) for m in TOKEN.finditer(text)]
    out = []
    for i, (t, a, b) in enumerate(toks):
        out.append((t, a, b))
        if i + 1 < len(toks):       #word pairs -> neighboring words, ignoring punctuation between them
            out.append((f"{t} {toks[i + 1][0]}", a, toks[i + 1][2]))
    return out


#for each signal/kept term -> bios, groups, positive bios that contain it, and occurrences inside a dictionary match
#counts all 300 bios (a term's use in negative bios is where false positives come from)
def count_terms(texts, groups, Y, kept):
    stats = {}
    for i, text in enumerate(texts):
        #character spans of every dictionary match in this bio, per signal
        matches = {s: [(m.start(), m.end()) for p in DICT_PATTERNS[s] for m in p.finditer(text)]
                   for s in SIGNALS}
        for term, a, b in term_spans(text):
            for j, s in enumerate(SIGNALS):
                if term not in kept[s]:
                    continue
                st = stats.setdefault((s, term), {"bios": set(), "groups": set(), "pos": set(), "n": 0, "inside": 0})
                st["bios"].add(i)
                st["groups"].add(groups[i])
                if Y[i, j]:
                    st["pos"].add(i)
                st["n"] += 1
                st["inside"] += any(x <= a and b <= y for x, y in matches[s])     #whole term has to sit inside the match
    return stats


#escapes characters LaTeX reads as commands
def tex_escape(s):
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s


#reads options, fits the models, builds the term table, writes outputs
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+")
    ap.add_argument("out_dir")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-groups", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    #keeps bios labeled on all 3 signals -> labels (Y), texts, provider groups
    df = read_labels(args.labels)
    df = df[df[SIGNALS].notna().all(axis=1)].reset_index(drop=True)
    Y = df[SIGNALS].astype(int).to_numpy()
    texts = df["text"].to_numpy()
    groups = df["group_id"].to_numpy()

    #same TF-IDF settings as tfidf_oof (word pairs, min_df=2, sublinear_tf), fit on all 300 bios
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    vocab = vec.get_feature_names_out()

    #1 model per signal -> keeps terms with nonzero weight and the C that CV picked
    #weights are log-odds per unit of TF-IDF -> compare within a signal, not across signals
    kept, chosen_c = {}, {}
    for j, s in enumerate(SIGNALS):
        clf = fit_model(X, Y[:, j], args.seed)
        coef = clf.coef_[0]
        kept[s] = {vocab[k]: float(coef[k]) for k in np.flatnonzero(coef)}
        chosen_c[s] = float(clf.C_[0]) if hasattr(clf, "C_") else float(clf.C)

    #1 row per signal/kept term -> weight, direction, counts, share inside dictionary matches
    stats = count_terms(texts, groups, Y, kept)
    rows = []
    for s in SIGNALS:
        for term, w in kept[s].items():
            st = stats.get((s, term), {"bios": set(), "groups": set(), "pos": set(), "n": 0, "inside": 0})
            share = st["inside"] / st["n"] if st["n"] else 0.0
            rows.append({"signal": s, "term": term, "weight": w, "pushes_toward": "yes" if w > 0 else "no",
                         "bios": len(st["bios"]), "positive_bios": len(st["pos"]), "groups": len(st["groups"]),
                         "occurrences": st["n"], "share_in_dictionary_match": share, "covered": share >= 0.5})
    res = pd.DataFrame(rows)
    res["signal"] = pd.Categorical(res["signal"], SIGNALS, ordered=True)
    res = res.sort_values(["signal", "weight"], ascending=[True, False]).reset_index(drop=True)

    #writes outside the repo (no IDs or text, but lists every kept term including rare ones)
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "feature_importance.csv", index=False)

    #prints summary per signal and builds .tex rows
    #share of yes-weight not covered uses all terms toward yes, not just the top ones
    summary, tex = {}, []
    print(f"TF-IDF fit on {len(df)} bios, {len(vocab):,} terms in the vocabulary")
    for s in SIGNALS:
        r = res[res["signal"] == s]
        yes = r[r["weight"] > 0]
        top = yes.head(args.top)
        uncovered = top[~top["covered"]]
        yes_weight = yes["weight"].sum()
        share_uncov = float(yes.loc[~yes["covered"], "weight"].sum() / yes_weight) if yes_weight else 0.0
        summary[s] = {"positives": int(Y[:, SIGNALS.index(s)].sum()), "C": chosen_c[s], "terms_kept": len(r),
                      "toward_yes": len(yes), "top_not_covered": len(uncovered),
                      "yes_weight_not_covered": share_uncov}
        print(f"\n{s}: C = {chosen_c[s]:g}, {len(r)} terms kept ({len(yes)} toward yes)")
        print(f"  top {len(top)} toward yes: {len(uncovered)} not covered by the dictionary; "
              f"uncovered terms carry {share_uncov:.0%} of all yes-weight")
        for _, t in uncovered.iterrows():
            flag = "" if t["groups"] >= args.min_groups else f"  [only {t['groups']} groups: left out of .tex]"
            print(f"    {t['term']:<28} {t['weight']:+.2f}  in {t['bios']} bios ({t['positive_bios']} positive), "
                  f"{t['share_in_dictionary_match']:.0%} inside dictionary matches{flag}")

        #only terms in at least --min-groups provider groups go in the .tex (so a practice's name can't reach the report)
        shown = top[top["groups"] >= args.min_groups]
        for i, (_, t) in enumerate(shown.iterrows()):
            label = SHORT[s] if i == 0 else ""
            tex.append(f"{label} & \\texttt{{{tex_escape(t['term'])}}} & {t['weight']:.2f} & {t['bios']} & "
                       f"{t['positive_bios']} & {t['share_in_dictionary_match'] * 100:.0f}\\% \\\\")
        tex.append("\\midrule")
    if tex and tex[-1] == "\\midrule":
        tex.pop()
    (out / "feature_importance_rows.tex").write_text("\n".join(tex) + "\n")

    #run record -> when, commit, files, settings, summary per signal
    #covered_threshold has to match the 0.5 used for "covered" above
    info = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "labels": [Path(p).name for p in args.labels], "bios": len(df), "vocabulary": len(vocab),
            "seed": args.seed, "top": args.top, "min_groups": args.min_groups, "covered_threshold": 0.5,
            "signals": summary}
    (out / "feature_importance_run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"\nWrote feature_importance.csv, feature_importance_rows.tex and "
          f"feature_importance_run_info.json to {out}")


if __name__ == "__main__":
    main()