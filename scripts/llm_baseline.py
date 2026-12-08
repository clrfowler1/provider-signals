"""Label bios with an open LLM (run through Ollama) and score it the same way as baselines.py cv.

Usage (in Colab -> notebooks/llm_baseline_colab.ipynb, with the files uploaded) :
    python llm_baseline.py run labeled.csv labeled_batch2.csv results --prompt v2 --shots 0
    python llm_baseline.py score labeled.csv labeled_batch2.csv results --prompt v2 --shots 0
    python llm_baseline.py run labeled.csv labeled_batch2.csv results --prompt v2 --shots 0 --test labeling_sheet_batch3.csv

Options :
    -run and score : --model (default gemma3:12b), --prompt v1 or v2 (default v1), --shots (default 0 6),
    --folds (default 5), --seed (default 2026)
    -run : --codebook (default codebook.md), --test SHEET.csv, --limit N (quick test), --num-ctx (default 8192),
    --max-example-words (default 300), --host (default http://localhost:11434)
    -score : --boot (default 1000)
    Run with --help for the full list.

What This Script Does :
1) run (cross-validation) : splits the labeled bios into the same grouped folds as baselines.py cv and has the model label every bio
    -same label files, --folds and --seed give the same folds
    -in the k-shot setting, the k worked examples come only from the other folds, never from the bio's own fold

2) run --test SHEET.csv (held-out batch) : labels the bios in SHEET.csv instead (ex: labeling_sheet_batch3.csv)
    -its label columns can be blank; the worked examples come from the labeled files

3) score : scores the cross-validation predictions like baselines.py cv
    -precision, recall and F1 per signal with cluster-bootstrap CIs, in the same layout as cv_results.csv

Prompt :
    -the model gets the "What you label" and "The three signals" sections of codebook.md and answers in JSON
    (for each signal, the exact phrase from the text and a 0/1 label)
    -temperature 0 and a fixed seed; trans = 1 sets LGBTQ = 1 (the model's own answer is kept in the raw_ columns)
    -v2 adds a short reminder of 4 codebook rules v1 got wrong most often on batches 1 and 2 (gender in a welcome
    list, gender identity as a concern, acronym alone, affordability without a reduced fee)
    -v2 files and results are named with "-v2", so v1 and v2 runs never mix

Note : predictions are saved as each bio finishes, so if a run stops, run it again with the same arguments and it
picks up where it left off
"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from baselines import SIGNALS, cluster_bootstrap, make_folds, prf

SYSTEM = """You label short profile texts written by mental health providers. Follow this codebook exactly.

{codebook}

Two more rules from the codebook:
- Negation and past tense: "I no longer offer..." or "I do not work with..." -> 0.
- Training counts if it signals service: "I am trained in gender-affirming care" -> 1. A credential with no client population named ("member of [organization]") -> 0.

The codebook mentions notes (e.g. note `generic-welcome`); ignore them. For each of the three signals give
"evidence": the shortest exact phrase from the text that justifies a 1, copied word for word (several pieces
separated by " | "), or "N/A" for a 0; then "label": 1 or 0. Answer with JSON only."""

REMINDERS = """Rules that are easy to get wrong (all from the codebook above):
- Gender named in a list of clients the provider welcomes or serves, in any wording ("all gender identities", "people of all genders", "diversity of sexual orientation, gender and ethnicity") -> trans_specific = 1 and lgbtq_affirming = 1, even when trans people are not named.
- Gender identity as a concern the provider treats ("gender identity issues") -> trans_specific = 1.
- An LGBTQ+ acronym alone ("LGBTQ community", "LGBTQI2S+") -> lgbtq_affirming = 1 but trans_specific = 0.
- sliding_scale = 1 only when this provider offers a reduced or adjustable fee. A promise to keep therapy affordable, lower rates for everyone, a free consultation, payment options or a payment plan with no reduction -> sliding_scale = 0."""

SCHEMA = {
    "type": "object",
    "properties": {s: {"type": "object",
                       "properties": {"evidence": {"type": "string"},
                                      "label": {"type": "integer", "enum": [0, 1]}},
                       "required": ["evidence", "label"]} for s in SIGNALS},
    "required": SIGNALS,
}


def build_system(codebook, prompt):
    """v1: the codebook sections and the output instructions. v2: the same, with REMINDERS added
    before the output instructions."""
    system = SYSTEM.format(codebook=codebook)
    if prompt == "v2":
        marker = "\n\nThe codebook mentions notes"
        system = system.replace(marker, "\n\n" + REMINDERS + marker, 1)
    return system


def load_labels(paths):
    """Same steps as baselines.py cv: stack the files, keep one row per provider, keep fully labeled rows."""
    df = pd.concat([pd.read_csv(p, dtype={s: "string" for s in SIGNALS} | {"provider_id": str}) for p in paths],
                   ignore_index=True)
    if len(paths) > 1:
        df = df.drop_duplicates("provider_id", keep="last")
    for s in SIGNALS:
        df[s] = pd.to_numeric(df[s].str.strip(), errors="coerce")
    df = df[df[SIGNALS].notna().all(axis=1)].reset_index(drop=True)
    if len(df) < 20:
        raise SystemExit(f"Only {len(df)} fully labeled rows -- label more first.")
    df[SIGNALS] = df[SIGNALS].astype(int)
    df["text"] = df["text" if "text" in df else "bio"].fillna("")
    return df


def cv_folds(df, k, seed):
    """The folds baselines.py cv uses: grouped, stratified on the rarest signal."""
    Y = df[SIGNALS].to_numpy()
    rarest = int(np.argmin(Y.sum(axis=0)))
    return make_folds(Y[:, rarest], df["group_id"].to_numpy(), k, seed)


def codebook_text(path):
    md = Path(path).read_text(encoding="utf-8")
    start, end = md.find("## What you label"), md.find("## General rules")
    if start < 0 or end < start:
        raise SystemExit(f"{path}: couldn't find the '## What you label' and '## General rules' headings.")
    return md[start:end].strip()


def pick_examples(train, k, rng, max_words):
    """k worked examples from the training rows: a trans positive, an LGBTQ-only positive and a
    sliding-scale positive, then bios negative on all three. Only bios of at most max_words words."""
    if k == 0:
        return train.iloc[0:0]
    pool = train[train["text"].str.split().str.len() <= max_words]
    if len(pool) < k:
        pool = train
    masks = [pool["trans_specific"] == 1,
             (pool["lgbtq_affirming"] == 1) & (pool["trans_specific"] == 0),
             pool["sliding_scale"] == 1]
    chosen = []
    for m in masks:
        cands = pool.index[m & ~pool.index.isin(chosen)]
        if len(chosen) < k and len(cands):
            chosen.append(rng.choice(cands))
    for m in [pool[SIGNALS].sum(axis=1) == 0, pd.Series(True, index=pool.index)]:
        cands = pool.index[m & ~pool.index.isin(chosen)]
        n = min(k - len(chosen), len(cands))
        if n > 0:
            chosen += list(rng.choice(cands, n, replace=False))
    return train.loc[rng.permutation(chosen)]


def user_msg(text):
    return f"Label this text:\n\n{text}"


def gold_answer(row):
    ans = {}
    for s in SIGNALS:
        ev = row.get("rationale_" + s)
        ev = "N/A" if row[s] == 0 else ("" if pd.isna(ev) else str(ev))
        ans[s] = {"evidence": ev, "label": int(row[s])}
    return json.dumps(ans, ensure_ascii=False)


def parse(content):
    try:
        d = json.loads(content)
        out = {}
        for s in SIGNALS:
            label = int(d[s]["label"])
            if label not in (0, 1):
                raise ValueError(label)
            out["raw_" + s] = label
            out["evidence_" + s] = str(d[s].get("evidence", ""))
        return out
    except (ValueError, KeyError, TypeError):
        return None


def ask(host, body, timeout=600, tries=3):
    for attempt in range(tries):
        try:
            r = requests.post(f"{host}/api/chat", json=body, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def model_info(host, model):
    try:
        version = requests.get(f"{host}/api/version", timeout=10).json().get("version")
        tags = requests.get(f"{host}/api/tags", timeout=10).json().get("models", [])
    except requests.RequestException:
        raise SystemExit(f"Can't reach Ollama at {host}. Is `ollama serve` running?")
    names = {model, model + ":latest"}
    match = [m for m in tags if m.get("name") in names or m.get("model") in names]
    if not match:
        raise SystemExit(f"Model {model} isn't downloaded yet. Run: ollama pull {model}")
    return {"ollama_version": version, "model": model, "digest": match[0].get("digest")}


def tag(model):
    return re.sub(r"[^\w.]+", "-", model)


def run_name(args):
    """Start of every output file name: the model, plus -v2 for the v2 prompt."""
    return tag(args.model) + ("" if args.prompt == "v1" else "-" + args.prompt)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def cmd_run(args):
    labeled = load_labels(args.labels)
    codebook = codebook_text(args.codebook)
    system = build_system(codebook, args.prompt)
    host = args.host.rstrip("/")
    info = model_info(host, args.model)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.test:
        test = pd.read_csv(args.test, dtype={"provider_id": str})
        test["text"] = test["text"].fillna("")
        plan, mode = [(0, labeled, test)], "test"
    else:
        folds = cv_folds(labeled, args.folds, args.seed)
        plan, mode = [(f, labeled.iloc[tr], labeled.iloc[te]) for f, (tr, te) in enumerate(folds)], "cv"
    options = {"temperature": 0, "seed": args.seed, "num_ctx": args.num_ctx, "num_predict": 400}

    run_info = info | {"prompt": args.prompt, "mode": mode, "label_files": [Path(p).name for p in args.labels],
                       "test_file": Path(args.test).name if args.test else None,
                       "n_bios": int(sum(len(te) for _, _, te in plan)), "folds": len(plan),
                       "seed": args.seed, "shots": args.shots, "options": options,
                       "max_example_words": args.max_example_words,
                       "codebook_sha256": sha(codebook), "system_prompt_sha256": sha(system),
                       "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / f"llm_{run_name(args)}_{mode}_run_info.json").write_text(json.dumps(run_info, indent=2))
    (out / f"llm_{run_name(args)}_system_prompt.txt").write_text(system, encoding="utf-8")

    for k in args.shots:
        path = out / f"llm_{run_name(args)}_{k}shot_{mode}.csv"
        done = set(pd.read_csv(path, dtype={"provider_id": str})["provider_id"]) if path.exists() else set()
        todo = sum(int((~te["provider_id"].isin(done)).sum()) for _, _, te in plan)
        if args.limit is not None:
            todo = min(todo, args.limit)
        print(f"{k}-shot: {len(done)} bios already done, {todo} to label now -> {path.name}")
        examples, n, t0 = [], 0, time.time()
        for f, train, test in plan:
            ex = pick_examples(train, k, np.random.default_rng([args.seed, k, f]), args.max_example_words)
            if set(ex["provider_id"]) & set(test["provider_id"]):
                raise SystemExit("A worked example is also a bio to be labeled. Check that the test sheet "
                                 "isn't one of the label files.")
            examples += [{"fold": f, "order": i, "provider_id": p} for i, p in enumerate(ex["provider_id"])]
            messages = [{"role": "system", "content": system}]
            for _, e in ex.iterrows():
                messages += [{"role": "user", "content": user_msg(e["text"])},
                             {"role": "assistant", "content": gold_answer(e)}]
            prefix_words = sum(len(m["content"].split()) for m in messages)
            longest = int(test["text"].str.split().str.len().max())
            if 1.5 * (prefix_words + longest) + 400 > args.num_ctx:
                print(f"  WARNING fold {f}: the longest prompt may not fit in --num-ctx {args.num_ctx}; raise it.")
            for _, row in test.iterrows():
                if row["provider_id"] in done or n >= todo:
                    continue
                body = {"model": args.model, "stream": False, "format": SCHEMA, "options": options,
                        "keep_alive": "60m",
                        "messages": messages + [{"role": "user", "content": user_msg(row["text"])}]}
                start = time.time()
                resp = ask(host, body)
                got = parse(resp.get("message", {}).get("content", ""))
                rec = {"provider_id": row["provider_id"], "fold": f, "parsed": int(got is not None)}
                for s in SIGNALS:
                    rec["raw_" + s] = got["raw_" + s] if got else np.nan
                    rec["evidence_" + s] = got["evidence_" + s] if got else ""
                for s in SIGNALS:
                    rec[s] = rec["raw_" + s]
                if rec["trans_specific"] == 1:
                    rec["lgbtq_affirming"] = 1
                rec["prompt_tokens"] = resp.get("prompt_eval_count")
                rec["seconds"] = round(time.time() - start, 2)
                pd.DataFrame([rec]).to_csv(path, mode="a", header=not path.exists(), index=False)
                n += 1
                if n % 25 == 0 or n == todo:
                    each = (time.time() - t0) / n
                    print(f"  {n}/{todo} bios, {each:.1f}s each, about {each * (todo - n) / 60:.0f} min left")
        if k:
            pd.DataFrame(examples).to_csv(out / f"llm_{run_name(args)}_{k}shot_{mode}_examples.csv", index=False)
    print("Done. Nothing printed here contains bio text; the output files do, so keep them out of the repo.")


def squash(s):
    s = str(s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def evidence_found(evidence, text):
    pieces = [p for p in re.split(r"\s*\|\s*", str(evidence)) if p.strip()]
    return bool(pieces) and all(squash(p) in squash(text) for p in pieces)


def cmd_score(args):
    df = load_labels(args.labels)
    Y, groups = df[SIGNALS].to_numpy(), df["group_id"].to_numpy()
    out = Path(args.out_dir)
    rows, oof, notes = [], df[["provider_id"] + SIGNALS].copy(), []
    for k in args.shots:
        path = out / f"llm_{run_name(args)}_{k}shot_cv.csv"
        pred = pd.read_csv(path, dtype={"provider_id": str}).drop_duplicates("provider_id", keep="last")
        pred = pred.set_index("provider_id")
        missing = int((~df["provider_id"].isin(pred.index)).sum())
        if missing:
            raise SystemExit(f"{path.name}: {missing} bios have no prediction yet. Finish the run first.")
        pred = pred.loc[df["provider_id"]]
        failed = int((pred["parsed"] == 0).sum())
        P = pred[SIGNALS].fillna(0).astype(int).to_numpy()
        model = f"LLM-{k}shot" if args.prompt == "v1" else f"LLM-{args.prompt}-{k}shot"
        ci = cluster_bootstrap(Y, P, groups, args.boot, args.seed)
        per_f1 = []
        for j, s in enumerate(SIGNALS):
            p, r, f = prf(Y[:, j], P[:, j])
            per_f1.append(f)
            rows.append({"model": model, "signal": s, "n": len(df), "positives": int(Y[:, j].sum()),
                         "precision": p, "recall": r, "f1": f, "f1_lo": ci[0, j], "f1_hi": ci[1, j]})
            oof[f"{model}_{s}"] = P[:, j]
            said = pred["raw_" + s] == 1
            ok = [evidence_found(e, t) for e, t in zip(pred.loc[said, "evidence_" + s], df.loc[said.values, "text"])]
            notes.append(f"{model} {s}: evidence found word for word in {sum(ok)}/{len(ok)} of its positives")
        rows.append({"model": model, "signal": "macro", "n": len(df), "positives": np.nan,
                     "precision": np.nan, "recall": np.nan, "f1": np.mean(per_f1),
                     "f1_lo": ci[0, -1], "f1_hi": ci[1, -1]})
        if failed:
            notes.append(f"{model}: {failed} answers couldn't be read and were scored as all 0")
    res = pd.DataFrame(rows)
    res.round(3).to_csv(out / f"llm_{run_name(args)}_cv_results.csv", index=False)
    oof.to_csv(out / f"llm_{run_name(args)}_oof_predictions.csv", index=False)

    names = {"lgbtq_affirming": "LGBTQ-aff.", "trans_specific": "Trans-spec.",
             "sliding_scale": "Sliding", "macro": "Macro"}
    lines = []
    for s in SIGNALS + ["macro"]:
        for i, model in enumerate(res["model"].unique()):
            r = res[(res.signal == s) & (res.model == model)].iloc[0]
            label = names[s] if i == 0 else ""
            if s == "macro":
                lines.append(f"{label} & {model} & & & {r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
            else:
                lines.append(f"{label} & {model} & {r.precision:.2f} & {r.recall:.2f} & "
                             f"{r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}] \\\\")
    (out / f"llm_{run_name(args)}_table2_rows.tex").write_text("\n".join(lines) + "\n")

    print(f"{len(df)} labeled bios, model {args.model}")
    print(res.round(2).to_string(index=False))
    print("\n" + "\n".join(notes))
    print(f"\nWrote llm_{run_name(args)}_cv_results.csv, _oof_predictions.csv and _table2_rows.tex to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["run", "score"]:
        p = sub.add_parser(name)
        p.add_argument("labels", nargs="+", help="labeled files from merge_labels.py; they are combined")
        p.add_argument("out_dir")
        p.add_argument("--model", default="gemma3:12b")
        p.add_argument("--prompt", choices=["v1", "v2"], default="v1")
        p.add_argument("--shots", type=int, nargs="+", default=[0, 6])
        p.add_argument("--folds", type=int, default=5)
        p.add_argument("--seed", type=int, default=2026)
    run, score = sub.choices["run"], sub.choices["score"]
    run.add_argument("--codebook", default="codebook.md")
    run.add_argument("--test", help="label this sheet instead of cross-validating")
    run.add_argument("--limit", type=int, help="label at most this many bios per setting (for a quick test)")
    run.add_argument("--num-ctx", type=int, default=8192)
    run.add_argument("--max-example-words", type=int, default=300)
    run.add_argument("--host", default="http://localhost:11434")
    score.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    {"run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
