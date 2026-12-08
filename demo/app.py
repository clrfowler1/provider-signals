"""Live demo: type a made-up bio and see how the keyword dictionary and TF-IDF label it.

Usage (from the repo folder):
    python demo/app.py [--train LABELED.csv [LABELED2.csv ...]] [--port 5001] [--lime-samples 500]
then open http://127.0.0.1:5001 in your browser. Stop it with Ctrl+C.

When it starts, the TF-IDF model is trained on the labeled batches (default: batches 1 and 2, the
training set that was scored on batch 3), with the same settings as baselines.py. The dictionary is
the frozen one from baselines.py.

For TF-IDF the page shows two explanations of each yes/no. "Exact" is each term's TF-IDF value times
its weight in the model, which a linear model gives directly. "LIME" (Ribeiro et al. 2016) treats the
model as a black box: it labels --lime-samples copies of the text with random words removed and fits a
small weighted linear model to those answers. The two are on different scales (log-odds vs.
probability) and LIME uses single words only, so compare which words matter and in which direction.
LIME needs `pip install lime`; without it the demo runs and leaves that column empty.

Privacy: the page only ever shows the text you type, never a training bio, and nothing you type is
saved. The app listens only on this computer (127.0.0.1).
"""

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from baselines import COMPILED, SIGNALS, dict_predict, negated  # noqa: E402

try:
    from lime.lime_text import LimeTextExplainer
except ImportError:
    LimeTextExplainer = None

NAMES = {"lgbtq_affirming": "LGBTQ-affirming", "trans_specific": "Trans-specific",
         "sliding_scale": "Sliding scale"}
DEFAULT_TRAIN = ["~/nlp-data/parsed/labeled.csv", "~/nlp-data/parsed/labeled_batch2.csv"]

# Made-up bios for the demo. None of them comes from a real profile.
EXAMPLES = [
    ("Gender in a welcome list",
     "I'm a licensed counselor who works with adults facing anxiety, depression and stress at work. "
     "I welcome clients of every race, religion, gender, and sexual orientation, and I want my office "
     "to be a place where you can be yourself."),
    ("Gender as a concern",
     "I help teens and young adults with self-esteem, family conflict, and exploring questions about "
     "gender and sexuality."),
    ("Paraphrased fee",
     "I keep a few lower-fee spots open each month for clients who are between jobs or in school."),
    ("Traps (all 0)",
     "Whether you are navigating a life transition, a breakup, or a new job, I can help. I'm happy to "
     "work with you to keep therapy affordable, and I offer a free 15-minute consultation."),
    ("Clear positives",
     "I am an LGBTQ+ affirming therapist and I write letters of support for gender-affirming surgery. "
     "I also offer a sliding scale for clients without insurance."),
    ("Negation",
     "I work with couples and families. I do not offer a sliding scale at this time."),
]


def train_tfidf(paths, seed):
    """Fit baselines.py's TF-IDF + L1 logistic regression once on all the labeled bios."""
    df = pd.concat([pd.read_csv(Path(p).expanduser(), dtype=str) for p in paths], ignore_index=True)
    df = df.drop_duplicates("provider_id", keep="last")
    for s in SIGNALS:
        df[s] = pd.to_numeric(df[s].str.strip(), errors="coerce")
    df = df[df[SIGNALS].notna().all(axis=1)]
    texts = df["text"].fillna("").to_numpy()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    models = {}
    for s in SIGNALS:
        y = df[s].astype(int).to_numpy()
        if y.sum() >= 3:
            clf = LogisticRegressionCV(Cs=[0.1, 1, 10, 100], penalty="l1", solver="liblinear", cv=3,
                                       scoring="f1", class_weight="balanced", max_iter=5000,
                                       random_state=seed)
        else:
            clf = LogisticRegression(penalty="l1", solver="liblinear", C=10, class_weight="balanced",
                                     random_state=seed)
        models[s] = clf.fit(X, y)
    return vec, models, len(df)


def dictionary_view(text):
    """The dictionary's labels, plus every keyword match (and whether a negation cancelled it)."""
    labels = dict_predict(text)
    matches = []
    for s in SIGNALS:
        for rx in COMPILED[s]:
            for m in rx.finditer(text):
                matches.append({"signal": s, "start": m.start(), "end": m.end(), "phrase": m.group(0),
                                "negated": negated(text, m.start())})
    return labels, matches


def tfidf_view(text, vec, models, top=5):
    """TF-IDF's label per signal and the terms in the text that push it most toward yes or no
    (each term's TF-IDF value times its weight in the model)."""
    x = vec.transform([text])
    feats = vec.get_feature_names_out()
    cols = x.nonzero()[1]
    out = {}
    for s, clf in models.items():
        coef = clf.coef_[0]
        terms = sorted(((feats[i], float(x[0, i] * coef[i])) for i in cols if coef[i] != 0),
                       key=lambda t: -abs(t[1]))
        out[s] = {"label": int(clf.predict(x)[0]), "terms": terms[:top]}
    return out


def lime_view(text, vec, models, seed, samples, top=5):
    """LIME's estimate of how much each word pushed TF-IDF toward yes, per signal."""
    if LimeTextExplainer is None:
        return None
    explainer = LimeTextExplainer(class_names=["no", "yes"], random_state=seed)
    out = {}
    for s, clf in models.items():
        exp = explainer.explain_instance(text, lambda docs: clf.predict_proba(vec.transform(docs)),
                                         num_features=top, num_samples=samples)
        out[s] = sorted(((w, c) for w, c in exp.as_list() if abs(c) >= 0.01), key=lambda t: -abs(t[1]))
    return out


def highlight(text, matches):
    """The typed text, HTML-escaped, with each dictionary match marked in its signal's color."""
    spans = sorted(matches, key=lambda m: (m["start"], -m["end"]))
    out, pos = [], 0
    for m in spans:
        if m["start"] < pos:
            continue
        out.append(html.escape(text[pos:m["start"]]))
        cls = f'{m["signal"]}{" negated" if m["negated"] else ""}'
        out.append(f'<mark class="{cls}">{html.escape(text[m["start"]:m["end"]])}</mark>')
        pos = m["end"]
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Provider signals demo</title>
<style>
 body { font-family: -apple-system, Helvetica, Arial, sans-serif; max-width: 1180px; margin: 2rem auto;
        padding: 0 1rem; font-size: 18px; color: #1f2328; }
 h1 { font-size: 1.6rem; margin-bottom: .2rem; } .sub { color: #57606a; margin-top: 0; }
 textarea { width: 100%; height: 8.5rem; font-size: 17px; padding: .6rem; box-sizing: border-box; }
 button { font-size: 16px; padding: .45rem .9rem; margin: .25rem .25rem 0 0; cursor: pointer; }
 .go { background: #1f6feb; color: white; border: none; border-radius: 6px; }
 .ex { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px; }
 table { border-collapse: collapse; width: 100%; margin-top: 1rem; }
 th, td { border-bottom: 1px solid #d0d7de; padding: .55rem .5rem; text-align: left; vertical-align: top; }
 .yes { color: #116329; font-weight: 700; } .no { color: #8c959f; font-weight: 700; }
 .chip { display: inline-block; border-radius: 10px; padding: 0 .45rem; margin: .1rem; font-size: 15px; }
 .pos { background: #dafbe1; } .neg { background: #eaeef2; color: #57606a; }
 .text { background: #f6f8fa; padding: .8rem; border-radius: 6px; line-height: 1.6; }
 mark { border-radius: 4px; padding: 0 .15rem; }
 mark.lgbtq_affirming { background: #ffd8b5; } mark.trans_specific { background: #d8b9ff; }
 mark.sliding_scale { background: #b6e3ff; } mark.negated { text-decoration: line-through; opacity: .6; }
 .legend mark { margin-right: .6rem; } .note { color: #57606a; font-size: 15px; margin-top: 1.2rem; }
</style></head><body>
<h1>Do therapist bios signal affirming care or sliding-scale fees?</h1>
<p class="sub">Type or pick a made-up bio. The frozen keyword dictionary and TF-IDF
(trained on {{ n_train }} hand-labeled bios) label it live.</p>
<form method="post">
 <textarea name="text" id="text" placeholder="Type a made-up therapist bio...">{{ text }}</textarea><br>
 <button class="go" type="submit">Label it</button>
 {% for name, ex in examples %}<button class="ex" type="button" onclick="pick({{ loop.index0 }})">{{ name }}</button>{% endfor %}
</form>
{% if result %}
<table>
 <tr><th>Signal</th><th>Dictionary</th><th>Matched keywords</th><th>TF-IDF</th><th>Exact term pushes</th><th>LIME word pushes</th></tr>
 {% for s in signals %}
 <tr>
  <td>{{ names[s] }}</td>
  <td class="{{ 'yes' if result.dict[s] else 'no' }}">{{ 'Yes' if result.dict[s] else 'No' }}</td>
  <td>{% for m in result.matches if m.signal == s %}<span class="chip {{ 'neg' if m.negated else 'pos' }}">{{ m.phrase }}{{ ' (negated)' if m.negated }}</span>{% else %}<span class="no">none</span>{% endfor %}
      {% if s == 'lgbtq_affirming' and result.dict[s] and not result.own_lgbtq %}<br><small>(set by the trans keyword: trans implies LGBTQ)</small>{% endif %}</td>
  <td class="{{ 'yes' if result.tfidf[s].label else 'no' }}">{{ 'Yes' if result.tfidf[s].label else 'No' }}</td>
  <td>{% for t, c in result.tfidf[s].terms %}<span class="chip {{ 'pos' if c > 0 else 'neg' }}">{{ t }} {{ '%+.2f'|format(c) }}</span>{% else %}<span class="no">none</span>{% endfor %}</td>
  <td>{% if result.lime is none %}<small>pip install lime</small>{% else %}{% for t, c in result.lime[s] %}<span class="chip {{ 'pos' if c > 0 else 'neg' }}">{{ t }} {{ '%+.2f'|format(c) }}</span>{% else %}<span class="no">none</span>{% endfor %}{% endif %}</td>
 </tr>
 {% endfor %}
</table>
<p class="legend"><mark class="lgbtq_affirming">LGBTQ keyword</mark><mark class="trans_specific">trans keyword</mark><mark class="sliding_scale">sliding-scale keyword</mark><mark class="sliding_scale negated">negated</mark></p>
<div class="text">{{ result.highlighted|safe }}</div>
{% endif %}
<p class="note">Green pushes TF-IDF toward yes, gray toward no. Exact = each term's TF-IDF value times its
model weight (log-odds). LIME = estimated from {{ lime_samples }} copies of your text with random words removed
(probability scale, single words). The LLM (gemma3 12B) isn't run live: it needs a GPU; its results are on the
slides. Nothing typed here is saved.</p>
<script>
const EXAMPLES = {{ example_texts|tojson }};
function pick(i) { document.getElementById("text").value = EXAMPLES[i]; document.forms[0].submit(); }
</script>
</body></html>"""


def create_app(train_paths, seed=2026, lime_samples=500):
    vec, models, n_train = train_tfidf(train_paths, seed)
    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def index():
        text = request.form.get("text", "").strip() if request.method == "POST" else ""
        result = None
        if text:
            labels, matches = dictionary_view(text)
            own = any(m["signal"] == "lgbtq_affirming" and not m["negated"] for m in matches)
            result = {"dict": labels, "matches": matches, "own_lgbtq": own,
                      "tfidf": tfidf_view(text, vec, models), "highlighted": highlight(text, matches),
                      "lime": lime_view(text, vec, models, seed, lime_samples)}
        return render_template_string(PAGE, text=text, result=result, signals=SIGNALS, names=NAMES,
                                      n_train=n_train, examples=EXAMPLES, lime_samples=lime_samples,
                                      example_texts=[t for _, t in EXAMPLES])

    app.config["N_TRAIN"] = n_train
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", default=DEFAULT_TRAIN)
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--lime-samples", type=int, default=500)
    args = ap.parse_args()
    app = create_app(args.train, args.seed, args.lime_samples)
    print(f"TF-IDF trained on {app.config['N_TRAIN']} bios. Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    if LimeTextExplainer is None:
        print("LIME isn't installed, so the LIME column will be empty. To add it: pip install lime")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
