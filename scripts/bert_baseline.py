"""Fine tune DistilBERT to label bios on the same grouped folds as baselines.py cv.

Usage (from the repo folder) :
    python scripts/bert_baseline.py cv labeled.csv labeled_batch2.csv results
    python scripts/bert_baseline.py test labeled.csv labeled_batch2.csv results --sheet labeling_sheet_batch3.csv

Options : --folds (default 5), --seed for the folds (default 2026), --train-seeds (default 2026 2027 2028),
--boot for bootstrap rounds (default 1000). Run with --help for the full list.

What This Script Does : 
1) CV : splits batches 1 and 2 into the same 5 folds as the dictionary, TF-IDF, and the LLM
    -For each fold, fine tunes DistilBERT 3 times on the other 4 folds
    -Then, labels the held out fold using an average of the 3 seeds' probabilities

2) Testing : fine tunes 3 times on all 300 training bios and labels the testing batch once
    -output has same label columns as the LLM, so score_heldout uses --llm "DistilBERT=PATH"

Note : Because batch 3 was already tested on with other models, no settings were tuned on batch 3 or on the cv scores

"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers     #provides DistilBERT and its tokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
#get_linear_schedule_with_warmup = dynamic learning rates (rises, then falls) -> based on OG Bert paper

#import signal names, precision/recall/F1 function (prf) from baselines
#import loading/cv functions from llm_baseline
from baselines import SIGNALS, cluster_bootstrap, prf
from llm_baseline import cv_folds, load_labels

#Because DistilBERT has a limit of 512 tokens, take the first 128 tokens and last 382 from longer bios
#(so the fee section doesn't get cut off)
HEAD, TAIL = 128, 382
#hide model loading messages
transformers.logging.set_verbosity_error()

#turns bio text into tokens for DistilBERT, cuts longer ones to just the head and tail
def encode(tok, texts):
    out, cut = [], 0
    for t in texts:
        ids = tok(t, add_special_tokens=False, verbose=False)["input_ids"]
        if len(ids) > HEAD + TAIL:
            ids, cut = ids[:HEAD] + ids[-TAIL:], cut + 1
        out.append([tok.cls_token_id] + ids + [tok.sep_token_id])
    return out, cut     #also returns how many bios got cut

#groups bios into batches, pads them to be the same length, and builds mask that tells which positions are padded
def batches(ids, rows, size, pad_id, Y=None):
    for i in range(0, len(rows), size):
        part = rows[i:i + size]
        width = max(len(ids[r]) for r in part)
        x = torch.full((len(part), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(part), width), dtype=torch.long)
        for j, r in enumerate(part):
            x[j, :len(ids[r])] = torch.tensor(ids[r])
            mask[j, :len(ids[r])] = 1
        yield x, mask, (torch.tensor(Y[part], dtype=torch.float) if Y is not None else None)

#fine tuning run : loads DistilBERT, trains it on train_rows for 10 epochs, returns probability of each signal for test_rows
def train_predict(args, tok, ids, Y, train_rows, test_rows, seed, device):
    transformers.set_seed(seed)
    #pretrained DistilBERT + new output layer w/ 3 outputs
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(SIGNALS), problem_type="multi_label_classification").to(device)
    pos = Y[train_rows].sum(axis=0) 
    #pos_weight weights positive instances count more in calculating the loss (without this, rare positive would be underpredicted)
    pos_weight = torch.tensor((len(train_rows) - pos) / np.maximum(pos, 1), dtype=torch.float, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    #optimizer = AdamW -> updates weights after each batch 
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * int(np.ceil(len(train_rows) / args.batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    amp = device.type == "cuda" #GPU
    #have to scale loss back up before backprop so half precision gradients don't disappear
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    rng = np.random.default_rng(seed)   #shuffles bios each epoch

    #training -> turns on dropout to reduce overfitting
    model.train()
    for _ in range(args.epochs):      #for each epoch -> shuffles bios, goes through in batches of 16
        for x, mask, y in batches(ids, rng.permutation(train_rows), args.batch_size, tok.pad_token_id, Y):
            #forward pass -> model's raw scores (logits) for each bio/signal
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(input_ids=x.to(device), attention_mask=mask.to(device)).logits
            loss = loss_fn(logits.float(), y.to(device))
            opt.zero_grad()     #reset gradients
            scaler.scale(loss).backward()   #backprop
            scaler.unscale_(opt)    #undoes scaling
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) #caps gradient at 1.0
            #updates weights
            scaler.step(opt)    
            scaler.update()
            sched.step()

    #evaluation -> turns off dropout 
    model.eval()
    probs = []
    with torch.no_grad():
        for x, mask, _ in batches(ids, test_rows, 32, tok.pad_token_id):    #goes through batches of 32
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(input_ids=x.to(device), attention_mask=mask.to(device)).logits
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    del model, opt
    if amp:
        torch.cuda.empty_cache()
    return np.vstack(probs)

#turns probabilities in 0/1
#applies rule that trans=1 means LGBTQ also =1
def to_labels(prob):
    raw = (prob >= 0.5).astype(int)
    final = raw.copy()
    lg, tr = SIGNALS.index("lgbtq_affirming"), SIGNALS.index("trans_specific")
    final[:, lg] = np.maximum(final[:, lg], final[:, tr])
    return raw, final

#for every bio, report model's answers and the final labels
def prediction_frame(ids, prob, raw, final, fold=None):
    out = pd.DataFrame({"provider_id": ids})
    if fold is not None:
        out["fold"] = fold
    for j, s in enumerate(SIGNALS):
        out["prob_" + s] = prob[:, j].round(4)
    for j, s in enumerate(SIGNALS):
        out["raw_" + s] = raw[:, j]
    for j, s in enumerate(SIGNALS):
        out[s] = final[:, j]
    return out

#calculate average F1 over all 3 signals
def macro_f1(Y, P):
    return float(np.mean([prf(Y[:, j], P[:, j])[2] for j in range(len(SIGNALS))]))

#picks the GPU, creates the output folder, starts the run record
def setup(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("Switch to GPU")
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    info = {"model": args.model, "transformers": transformers.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,        #cuda = GPU
            "label_files": [Path(p).name for p in args.labels], "train_seeds": args.train_seeds,
            "settings": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                         "weight_decay": args.weight_decay, "warmup": 0.1, "max_tokens": 512,
                         "head_tokens": HEAD, "tail_tokens": TAIL, "threshold": 0.5,
                         "pos_weight": "negatives / positives per signal"},
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return device, out, info, "bert_" + args.model.rstrip("/").split("/")[-1]

#CV on batches 1 and 2 -> probabilities are averaged over the 3 seeds before the 0.5 cut
#individual seeds' macroo F1 saved separately (in macro_f1_by_seed) -> shows how much fine tuning varies run to run
def cmd_cv(args):
    device, out, info, name = setup(args)
    df = load_labels(args.labels)
    Y, groups = df[SIGNALS].to_numpy(), df["group_id"].to_numpy()
    folds = cv_folds(df, args.folds, args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids, cut = encode(tok, df["text"].tolist())
    print(f"{len(df)} labeled bios, {len(folds)} folds, {len(args.train_seeds)} seeds; "
          f"{cut} bios longer than 512 tokens were cut to head + tail")

    probs = np.zeros((len(args.train_seeds), len(df), len(SIGNALS)))
    fold_of = np.zeros(len(df), dtype=int)
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        fold_of[te] = f
        for i, seed in enumerate(args.train_seeds):
            probs[i, te] = train_predict(args, tok, ids, Y, tr, te, seed, device)
            print(f"  fold {f + 1}/{len(folds)}, seed {seed} done ({(time.time() - t0) / 60:.1f} min so far)")

    mean = probs.mean(axis=0)
    raw, P = to_labels(mean)
    prediction_frame(df["provider_id"], mean, raw, P, fold_of).to_csv(out / f"{name}_cv_predictions.csv", index=False)

    model = "DistilBERT"
    ci = cluster_bootstrap(Y, P, groups, args.boot, args.seed)
    rows, per_f1 = [], []
    for j, s in enumerate(SIGNALS):
        p, r, f1 = prf(Y[:, j], P[:, j])
        per_f1.append(f1)
        rows.append({"model": model, "signal": s, "n": len(df), "positives": int(Y[:, j].sum()),
                     "precision": p, "recall": r, "f1": f1, "f1_lo": ci[0, j], "f1_hi": ci[1, j]})
    rows.append({"model": model, "signal": "macro", "n": len(df), "positives": np.nan, "precision": np.nan,
                 "recall": np.nan, "f1": np.mean(per_f1), "f1_lo": ci[0, -1], "f1_hi": ci[1, -1]})
    res = pd.DataFrame(rows)
    res.round(3).to_csv(out / f"{name}_cv_results.csv", index=False)

    names = {"lgbtq_affirming": "LGBTQ-aff.", "trans_specific": "Trans-spec.", "sliding_scale": "Sliding",
             "macro": "Macro"}
    lines = []
    for _, r in res.iterrows():
        if r.signal == "macro":
            lines.append(f"{names[r.signal]} & {model} & & & {r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
        else:
            lines.append(f"{names[r.signal]} & {model} & {r.precision:.2f} & {r.recall:.2f} & "
                         f"{r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
    (out / f"{name}_cv_table2_rows.tex").write_text("\n".join(lines) + "\n")

    per_seed = {str(seed): round(macro_f1(Y, to_labels(probs[i])[1]), 3) for i, seed in enumerate(args.train_seeds)}
    info |= {"mode": "cv", "n_bios": len(df), "folds": len(folds), "fold_seed": args.seed, "truncated_bios": cut,
             "macro_f1_by_seed": per_seed, "macro_f1": round(float(np.mean(per_f1)), 3),
             "minutes": round((time.time() - t0) / 60, 1)}
    (out / f"{name}_cv_run_info.json").write_text(json.dumps(info, indent=2) + "\n")

    print("\n" + res.round(2).to_string(index=False))
    print(f"\nMacro F1 of each seed on its own: {per_seed}")
    print(f"\nWrote {name}_cv_predictions.csv, _cv_results.csv, _cv_table2_rows.tex and _cv_run_info.json to {out}")

#trains on all 300 training examples and labels the test set
def cmd_test(args):
    device, out, info, name = setup(args)
    df = load_labels(args.labels)
    test = pd.read_csv(args.sheet, dtype={"provider_id": str})
    test["text"] = test["text"].fillna("")
    if test.empty:
        raise SystemExit("The sheet has no bios.")
    if set(test["provider_id"]) & set(df["provider_id"]):
        raise SystemExit("Some bios in the sheet are also in the label files.")
    tok = AutoTokenizer.from_pretrained(args.model)
    ids, cut = encode(tok, df["text"].tolist() + test["text"].tolist())
    Y = np.vstack([df[SIGNALS].to_numpy(), np.zeros((len(test), len(SIGNALS)), dtype=int)])
    tr, te = np.arange(len(df)), np.arange(len(df), len(df) + len(test))
    print(f"Training on {len(df)} labeled bios, labeling {len(test)} bios, {len(args.train_seeds)} seeds; "
          f"{cut} bios longer than 512 tokens were cut to head + tail")

    t0, probs = time.time(), []
    for seed in args.train_seeds:
        probs.append(train_predict(args, tok, ids, Y, tr, te, seed, device))
        print(f"  seed {seed} done ({(time.time() - t0) / 60:.1f} min so far)")
    mean = np.mean(probs, axis=0)
    raw, P = to_labels(mean)
    prediction_frame(test["provider_id"], mean, raw, P).to_csv(out / f"{name}_test.csv", index=False)

    info |= {"mode": "test", "test_file": Path(args.sheet).name, "n_train": len(df), "n_test": len(test),
             "truncated_bios": cut, "minutes": round((time.time() - t0) / 60, 1)}
    (out / f"{name}_test_run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"\nPredicted positives: " + ", ".join(f"{s} {int(P[:, j].sum())}" for j, s in enumerate(SIGNALS)))
    print(f"Wrote {name}_test.csv and {name}_test_run_info.json to {out}")

#reads command (either cv or test) and its options
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ["cv", "test"]:
        p = sub.add_parser(cmd)
        p.add_argument("labels", nargs="+", help="labeled files from merge_labels.py (combined)")
        p.add_argument("out_dir")
        p.add_argument("--model", default="distilbert-base-uncased")
        p.add_argument("--train-seeds", type=int, nargs="+", default=[2026, 2027, 2028])
        p.add_argument("--epochs", type=int, default=10)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--lr", type=float, default=3e-5)
        p.add_argument("--weight-decay", type=float, default=0.01)
    sub.choices["cv"].add_argument("--folds", type=int, default=5)
    sub.choices["cv"].add_argument("--seed", type=int, default=2026, help="fold seed, as in baselines.py cv")
    sub.choices["cv"].add_argument("--boot", type=int, default=1000)
    sub.choices["test"].add_argument("--sheet", required=True, help="bios to label, ex: labeling_sheet_batch3.csv")
    args = ap.parse_args()
    {"cv": cmd_cv, "test": cmd_test}[args.cmd](args)


if __name__ == "__main__":
    main()