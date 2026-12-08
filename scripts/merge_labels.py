"""Merge a hand-labeled workbook with its clean labeling sheet into 1 label file.

Usage (from the repo folder) :
    python scripts/merge_labels.py LABELED.xlsx ~/nlp-data/parsed/labeling_sheet_batch3.csv ~/nlp-data/parsed/labeled_batch3.csv

Inputs and Outputs :
1) LABELED.xlsx : the workbook labeled in Excel (Excel web -> File -> Save As -> Download a Copy, not a .csv export)
2) CLEAN_SHEET.csv : the untouched .csv that baselines.py sample (or sample_heldout.py) wrote for the same batch
3) OUT.csv : the merged label file that baselines.py cv reads

What This Script Does :
1) reads labeled workbook and the untouched .csv given by `baselines.py sample` for the same batch

2) checks that both have the same provider_ids

3) builds a merged table that contains provider_id, group_id, and text from the .csv and labels,
rationales, and notes from the workbook

4) checks every row against the codebook (i.e. both text bodies match, labels are 0/1/blank, every 1 has a rationale,
and trans=1 always accompanies LGBTQ=1)

5) If anything fails, prints the problem and does not write anything. Otherwise, writes OUT.csv
in the col order `baselines.py cv` expects and prints the counts

"""

import argparse
import re
import sys

import pandas as pd
from ftfy import fix_encoding       #handles any garbled Excel characters

#EMPTY = handles the ways no rationale can present
SIGNALS = ["lgbtq_affirming", "trans_specific", "sliding_scale"]
COLUMNS = ["provider_id", "group_id", "text"] + SIGNALS + ["rationale_" + s for s in SIGNALS] + ["notes"]
EMPTY = {"", "N/A", "n/a", "NA"}

#trims a run of whitespace to a single space and sets to lowercase, deals with different apostrophe types
def squash(s):
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()

#trims whitespace and drops the '.0' that Excel adds when it treats ID's like numbers instead of labels
def clean_id(s):
    return s.strip().removesuffix(".0")

#reads the files, write the merged output 
def main():
    #sets up the 3 command line arguments in order (labeled workbook, clean .csv, output file)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labeled")
    ap.add_argument("clean")
    ap.add_argument("out")
    args = ap.parse_args()

    #reads both files with every cell as text 
    #then, cleans IDs and uses them as row indices for each table
    lab = pd.read_excel(args.labeled, sheet_name=0, dtype=str, keep_default_na=False)
    ref = pd.read_csv(args.clean, dtype=str, keep_default_na=False)
    for df in (lab, ref):
        df["provider_id"] = df["provider_id"].map(clean_id)
    lab = lab.set_index("provider_id")
    ref = ref.set_index("provider_id")
    problems = []   #collects anything that fails

    #compares the 2 lists of IDs and records any that's only in 1 of the files
    missing, extra = set(ref.index) - set(lab.index), set(lab.index) - set(ref.index)
    if missing:
        problems.append(f"{len(missing)} provider_ids in the clean sheet are missing from the workbook: {sorted(missing)[:10]}")
    if extra:
        problems.append(f"{len(extra)} provider_ids in the workbook are not in the clean sheet: {sorted(extra)[:10]}")

    #builds the merged table
    out = ref.loc[ref.index.intersection(lab.index, sort=False), ["group_id", "text"]].copy()   #from clean .csv
    for col in COLUMNS[3:]:
        out[col] = lab.loc[out.index, col].map(lambda v: fix_encoding(v).strip())   #from labeled workbook
    for s in SIGNALS:
        out[s] = out[s].str.removesuffix(".0")

    #counts how many texts from the workbook needed repair
    #checks each workbook text against the clean text to make sure no edits happened/rows shifted in Excel
    repaired = sum(fix_encoding(t) != t for t in lab.loc[out.index, "text"])
    for pid in out.index:
        if squash(fix_encoding(lab.at[pid, "text"])) != squash(out.at[pid, "text"]):
            problems.append(f"{pid}: workbook text does not match the clean sheet (rows misaligned or text edited?)")
    
    #codebook checks, row by row and signal by signal, 4 things:
            #1 : label must be 0, 1, or blank
            #2 : 1's must have rationale 
            #3 : rationale must come directly from bio text
            #4 : trans_specific = 1 requires lgbtq_affirming = 1
    for pid, row in out.iterrows():
        for s in SIGNALS:
            if row[s] not in {"0", "1", ""}:
                problems.append(f"{pid}: {s} is {row[s]!r}; expected 0, 1 or blank")
            if row[s] == "1":
                rationale = row["rationale_" + s]
                if rationale in EMPTY:
                    problems.append(f"{pid}: {s} = 1 but rationale_{s} is empty")
                for piece in (p.strip() for p in rationale.split("|")):
                    if piece and piece not in EMPTY and squash(piece) not in squash(row["text"]):
                        problems.append(f"{pid}: rationale_{s} piece not found in the text: {piece[:70]!r}")
        if row["trans_specific"] == "1" and row["lgbtq_affirming"] != "1":
            problems.append(f"{pid}: trans_specific = 1 but lgbtq_affirming is {row['lgbtq_affirming']!r}")

    #if any problems, print all with its provider_id and stops before output file is written
    if problems:
        print(f"Not written: {len(problems)} problem(s) to fix in {args.labeled}:")
        print("\n".join("  " + p for p in problems))
        sys.exit(1)

    #if no problems, counts rows with a blank label, writes OUT.csv with cols in COLUMNS order, and prints how many
    #bios were written, how many texts were repaired, and the positives per signal
    blank = int((out[SIGNALS] == "").any(axis=1).sum())
    out.reset_index()[COLUMNS].to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(out)} bios ({len(out) - blank} fully labeled, {blank} with a blank label)")
    print(f"  garbled texts repaired: {repaired}")
    print("  positives: " + ", ".join(f"{s}={int((out[s] == '1').sum())}" for s in SIGNALS))


if __name__ == "__main__":
    main()