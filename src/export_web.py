"""Mengekspor model tersimpan (models/<versi>/model.joblib) ke JSON untuk aplikasi web
(docs/index.html) yang dijalankan GitHub Pages di browser, tanpa server dan tanpa melatih ulang.

    python src/export_web.py
"""
import json

import joblib

from data import ROOT
from preprocess import EMOJI_GROUPS, load_kamus

OUT = ROOT / "docs" / "model"


def export(version):
    mdir = ROOT / "models" / version
    model = joblib.load(mdir / "model.joblib")
    cfg = json.load(open(mdir / "config.json", encoding="utf-8"))
    labels = [v for _, v in sorted(json.load(open(mdir / "label_map.json")).items(), key=lambda kv: int(kv[0]))]
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    cc = clf.calibrated_classifiers_[0]           # ensemble=False -> satu estimator dilatih pada seluruh train
    vocab = [None] * len(tfidf.vocabulary_)
    for term, i in tfidf.vocabulary_.items():
        vocab[i] = term
    data = dict(
        version=version, labels=labels,
        config={k: cfg[k] for k in ["model_version", "classifier", "C", "preprocess_version", "n_features",
                                    "test_macro_f1", "n_train", "created"]},
        ngram_range=list(tfidf.ngram_range), sublinear_tf=tfidf.sublinear_tf, norm=tfidf.norm,
        vocab=vocab, idf=[round(float(x), 6) for x in tfidf.idf_],
        coef=[[round(float(x), 6) for x in row] for row in cc.estimator.coef_],
        intercept=[round(float(x), 6) for x in cc.estimator.intercept_],
        calib=[[float(c.a_), float(c.b_)] for c in cc.calibrators],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"model_{version}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    for v in ["v1", "v2"]:
        export(v)
    kamus = load_kamus(ROOT / "data/raw/new_kamusalay.csv")
    with open(OUT / "kamus_alay.json", "w", encoding="utf-8") as f:
        json.dump(dict(kamus=kamus, emoji_groups=EMOJI_GROUPS), f, ensure_ascii=False, separators=(",", ":"))
    for p in sorted(OUT.iterdir()):
        print(p.name, round(p.stat().st_size / 1024), "KB")
