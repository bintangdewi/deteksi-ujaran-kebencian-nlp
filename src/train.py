"""Pipeline OFFLINE: preprocessing -> split -> TF-IDF -> pelatihan -> evaluasi -> penyimpanan.

Pemakaian:
    python src/train.py --version v1
    python src/train.py --version v2 --feedback data/feedback/koreksi_siklus1_v1.csv

Aturan kejujuran eksperimen:
- vectorizer & model di-fit hanya pada train (ditambah koreksi umpan balik untuk v2);
- hyperparameter dipilih dengan macro-F1 validation;
- test dipakai sekali per versi model, setelah konfigurasi dikunci.
"""
import argparse
import json
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data import LABELS, LABEL2ID, ROOT, SEED, build_splits
from preprocess import load_kamus, preprocess

TFIDF_PARAMS = dict(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b")
GRID = {
    "logreg": [1, 2, 5, 10, 20, 50, 100],
    "linear_svm": [0.05, 0.1, 0.25, 0.5, 1.0],
}


def make_clf(name, C):
    if name == "logreg":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED)
    return LinearSVC(C=C, class_weight="balanced", random_state=SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--feedback", default=None, help="CSV koreksi umpan balik (teks,label_benar)")
    args = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED)
    v = args.version
    mdir = ROOT / "models" / v
    rdir = ROOT / "results" / v
    mdir.mkdir(parents=True, exist_ok=True); rdir.mkdir(parents=True, exist_ok=True)

    (train, val, test), n_conflict = build_splits(v)
    kamus = load_kamus(ROOT / "data/raw/new_kamusalay.csv")
    n_fb = 0
    if args.feedback:
        fb = pd.read_csv(ROOT / args.feedback)
        fb = fb[fb["label_benar"].isin(LABELS)]
        fb_df = pd.DataFrame({"clean": fb["teks"].apply(lambda t: preprocess(t, kamus, v)),
                              "y": fb["label_benar"].map(LABEL2ID), "label": fb["label_benar"]})
        uji = pd.read_csv(ROOT / "data" / "uji_baru.csv")
        uji_clean = set(uji["teks"].apply(lambda t: preprocess(t, kamus, v)))
        overlap = set(fb_df["clean"]) & (set(val["clean"]) | set(test["clean"]) | uji_clean)
        assert not overlap, "koreksi umpan balik bocor ke val/test"
        train = pd.concat([train[["clean", "y", "label"]], fb_df], ignore_index=True)
        n_fb = len(fb_df)
    print(f"[{v}] train={len(train)} val={len(val)} test={len(test)} (+{n_fb} koreksi umpan balik)")

    # --- representasi: fit HANYA pada train ---
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    Xtr = vec.fit_transform(train["clean"]); Xva = vec.transform(val["clean"])
    print("jumlah fitur:", Xtr.shape[1])

    # --- pelatihan + pemilihan konfigurasi di validation ---
    rows = []
    for name, Cs in GRID.items():
        for C in Cs:
            t0 = time.perf_counter()
            clf = make_clf(name, C).fit(Xtr, train["y"])
            dt = time.perf_counter() - t0
            pv = clf.predict(Xva)
            rows.append(dict(model=name, C=C, val_macro_f1=f1_score(val["y"], pv, average="macro"),
                             val_acc=(pv == val["y"]).mean(), train_sec=round(dt, 2)))
    grid = pd.DataFrame(rows).round(4)
    grid.to_csv(rdir / "pemilihan_validation.csv", index=False)
    best_per = grid.loc[grid.groupby("model")["val_macro_f1"].idxmax()].set_index("model")
    print(best_per)
    winner = best_per["val_macro_f1"].idxmax()
    C_best = float(best_per.loc[winner, "C"])

    # --- evaluasi kedua pendekatan terbaik pada test (sekali, konfigurasi sudah terkunci) ---
    Xte = vec.transform(test["clean"])
    summary, preds = [], {}
    for name in GRID:
        C = float(best_per.loc[name, "C"])
        clf = make_clf(name, C).fit(Xtr, train["y"])
        pt = clf.predict(Xte); preds[name] = pt
        rep = classification_report(test["y"], pt, target_names=LABELS, output_dict=True, zero_division=0)
        summary.append(dict(versi=v, model=name, C=C,
                            val_macro_f1=best_per.loc[name, "val_macro_f1"],
                            test_macro_f1=round(rep["macro avg"]["f1-score"], 4),
                            test_acc=round(rep["accuracy"], 4),
                            **{f"recall_{l}": round(rep[l]["recall"], 4) for l in LABELS},
                            **{f"precision_{l}": round(rep[l]["precision"], 4) for l in LABELS},
                            terpilih=(name == winner)))
        cm = pd.DataFrame(confusion_matrix(test["y"], pt), index=[f"asli_{l}" for l in LABELS],
                          columns=[f"pred_{l}" for l in LABELS])
        cm.to_csv(rdir / f"confusion_matrix_{name}.csv")
    pd.DataFrame(summary).to_csv(rdir / "hasil_evaluasi.csv", index=False)

    # --- model akhir: pipeline TF-IDF + klasifier terpilih (dengan probabilitas) ---
    base = make_clf(winner, C_best)
    if winner == "linear_svm":
        base = CalibratedClassifierCV(base, cv=5, method="sigmoid", ensemble=False)
    final = Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)), ("clf", base)])
    final.fit(train["clean"], train["y"])
    proba = final.predict_proba(test["clean"])
    pt = proba.argmax(1)
    test_out = test[["row_id", "Tweet", "clean", "label"]].copy() if "row_id" in test else test.copy()
    test_out["pred"] = [LABELS[i] for i in pt]
    for i, l in enumerate(LABELS):
        test_out[f"p_{l}"] = proba[:, i].round(4)
    test_out.to_csv(rdir / "prediksi_test.csv", index=False)
    final_f1 = f1_score(test["y"], pt, average="macro")
    pd.DataFrame(confusion_matrix(test["y"], pt), index=[f"asli_{l}" for l in LABELS],
                 columns=[f"pred_{l}" for l in LABELS]).to_csv(rdir / "confusion_matrix_model_akhir.csv")
    rep = classification_report(test["y"], pt, target_names=LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(rdir / "laporan_klasifikasi_model_akhir.csv")

    joblib.dump(final, mdir / "model.joblib", compress=3)
    json.dump({str(i): l for i, l in enumerate(LABELS)}, open(mdir / "label_map.json", "w"), indent=2)
    cfg = dict(model_version=v, created=datetime.now().isoformat(timespec="seconds"),
               task="klasifikasi 3 kelas tweet: bersih / kasar / ujaran_kebencian",
               preprocess_version=v, preprocess_module="src/preprocess.py",
               kamus_alay="data/raw/new_kamusalay.csv", seed=SEED,
               preprocess_steps=["byte emoji -> token emoji" + (" bernama kelompok" if v != "v1" else ""),
                                 "emoji Unicode -> token emoji_<kelompok>" if v != "v1" else "emoji Unicode tidak ditangani (terbuang)",
                                 "USER -> mentionuser, URL -> tautanurl", "hapus RT, case folding, &amp; -> dan, hapus #",
                                 "angka >= 8 digit -> angkapanjang",
                                 "angka/simbol pengganti huruf dinormalkan (4nj1ng -> anjing)" if v != "v1" else "-",
                                 "huruf berulang >= 3 -> 1", "hapus tanda baca, tokenisasi spasi",
                                 "normalisasi kamus alay (token khusus dikecualikan)",
                                 "tanpa stopword removal, tanpa stemming"],
               online_input_adapter="@username -> USER, tautan -> URL, email/angka panjang disamarkan (src/inference.py)",
               split="80/10/10 stratified, dedup teks bersih v1, konflik anotasi dibuang",
               n_train=len(train), n_val=len(val), n_test=len(test), n_feedback_added=n_fb,
               n_conflict_texts=int(n_conflict),
               tfidf={k: (list(x) if isinstance(x, tuple) else x) for k, x in TFIDF_PARAMS.items()},
               n_features=int(final.named_steps["tfidf"].vocabulary_.__len__()),
               classifier=winner, C=C_best, class_weight="balanced",
               calibrated=(winner == "linear_svm"),
               selection_metric="macro-F1 validation", test_macro_f1=round(final_f1, 4),
               versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                             pandas=pd.__version__, numpy=np.__version__),
               dataset="Ibrohim & Budi (2019), CC BY-NC-SA 4.0")
    json.dump(cfg, open(mdir / "config.json", "w"), indent=2, ensure_ascii=False)
    print("terpilih:", winner, "C=", C_best, "test macro-F1 model akhir:", round(final_f1, 4))


if __name__ == "__main__":
    main()
