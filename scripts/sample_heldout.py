"""Draw the held-out test batch : a stratified sample with known weights.

Usage (from the repo folder) :
    python scripts/sample_heldout.py ~/nlp-data/parsed/profiles.csv ~/nlp-data/parsed --exclude ~/nlp-data/parsed/labeled.csv ~/nlp-data/parsed/labeled_batch2.csv

Options : --n-per-stratum (default 50), --text bio or all (default all), --min-words (default 20), --seed (default 2028),
--name (default labeling_sheet_batch3). Run with --help for the full list.

What This Script Does :
1) Reads profiles.csv and keeps the bios with at least --min-words words

2) Drops every bio that has already been labeled in a previous batch and any bio that shares text with another bio/group

3) Sorts the remaining bios into one of the following stratum :
    1. dict_hit = the frozen dictionary flags at least one signal
    2. tag_no_dict = no dictionary hit, but provider checked an LGBTQ/trans-specific checkbox or
    listed sliding scale in their fee section
    3. rest = bios that don't fit into above categorizations

4) Draws the same number of bios randomly from each stratum and records each stratum's weight as size / number drawn

5) Shuffles draws and writes 3 files : the .xlsx to be labeled, the clean .csv, and a _strata.csv to record weights

"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import SIGNALS, TAGS, dict_frame, get_text, read_ids, write_labeling_workbook       #import functions from baselines

STRATA = ["dict_hit", "tag_no_dict", "rest"]

#Reads the arguments
#   profiles        profiles.csv from parse_profiles.py
#   out_dir         folder for the three output files (created if missing)
#   --exclude       every label file whose bios cannot be drawn again
#   --n-per-stratum bios drawn from each stratum 
#   --text          which text goes on the sheet and into the dictionary
#   --min-words     shortest bio allowed
#   --seed          seed for the random draw
#   --name          start of the three output file names
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profiles")
    ap.add_argument("out_dir")
    ap.add_argument("--exclude", nargs="+", required=True,
                    help="label files (csv or xlsx) whose provider_ids must not be drawn again")
    ap.add_argument("--n-per-stratum", type=int, default=50)
    ap.add_argument("--text", choices=["bio", "all"], default="all")
    ap.add_argument("--min-words", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--name", default="labeling_sheet_batch3")
    args = ap.parse_args()

#reads profiles.csv and keeps bios with at least --min-words words
    df = pd.read_csv(args.profiles, dtype={"provider_id": str})
    df = df[df["bio_words"] >= args.min_words].copy()

    #collects provider_ids in --exclude files and marks them for removal
    done = set().union(*(read_ids(p) for p in args.exclude))
    hit = df["provider_id"].isin(done)
    drop = hit | df["bio_hash"].isin(df.loc[hit, "bio_hash"]) | df["group_id"].isin(df.loc[hit, "group_id"])
    print(f"Excluding {int(hit.sum())} labeled bios ({int(drop.sum())} profiles incl. copies and same-group profiles).")
    df = df[~drop].drop_duplicates("bio_hash").copy()       #and here they actually get dropped

    #builds each bio's text, runs dictionary on it, assigns to stratum
    df["text"] = get_text(df, args.text)
    any_dict = dict_frame(df["text"]).sum(axis=1) > 0
    any_tag = pd.concat([pd.to_numeric(df[TAGS[s]], errors="coerce") == 1 for s in SIGNALS], axis=1).any(axis=1)
    df["stratum"] = np.where(any_dict, "dict_hit", np.where(any_tag, "tag_no_dict", "rest"))

    #for each stratum, draws n bios randomly without replacement and records the stratum's size, 
    #number of draws, and the stratum's weight
    rng = np.random.default_rng(args.seed)
    picks, rows = [], []
    for st in STRATA:
        pool = df.index[df["stratum"] == st].to_numpy()
        k = min(args.n_per_stratum, len(pool))
        chosen = rng.choice(pool, k, replace=False) if k else np.array([], dtype=pool.dtype)
        picks.extend(chosen)
        rows.append({"stratum": st, "stratum_size": len(pool), "n_drawn": k,
                     "weight": len(pool) / k if k else np.nan})
    picks = np.array(picks)     #turns sample into 1 array and then shuffles
    rng.shuffle(picks)

    #build the labeling sheet, just like for batches 1 and 2 (from `baselines.py`)
    sheet = df.loc[picks, ["provider_id", "group_id", "text"]].reset_index(drop=True)
    for s in SIGNALS:
        sheet[s] = ""
    for s in SIGNALS:
        sheet["rationale_" + s] = ""
    sheet["notes"] = ""

    out = Path(args.out_dir)        #creates output folder 
    out.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out / f"{args.name}.csv", index=False)
    write_labeling_workbook(sheet, out / f"{args.name}.xlsx")

    #writes the _strata.csv with one row per drawn bio with provider_id, stratum, stratum_size, n_drawn, and weight
    summary = pd.DataFrame(rows).set_index("stratum")
    strata = df.loc[picks, ["provider_id", "stratum"]].reset_index(drop=True)
    strata = strata.join(summary, on="stratum")
    strata.to_csv(out / f"{args.name}_strata.csv", index=False)

    #prints results of the script
    print(f"Eligible bios: {len(df)}  (text: {'bio + other statements' if args.text == 'all' else 'bio only'})")
    print(summary.to_string())
    print(f"Wrote {len(sheet)} bios")
    print(f"  label in:   {out / (args.name + '.xlsx')}")
    print(f"  clean copy: {out / (args.name + '.csv')}  (keep untouched; merge_labels.py uses it)")
    print(f"  strata:     {out / (args.name + '_strata.csv')}  (don't open until labeling is done)")


if __name__ == "__main__":
    main()