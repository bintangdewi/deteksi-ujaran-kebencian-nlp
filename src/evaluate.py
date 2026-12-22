"""Evaluasi lanjutan: perbandingan versi model (test + data uji baru), analisis kesalahan,
dan pengukuran waktu respons pipeline online.

    python src/evaluate.py
"""
import json
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from data import LABELS, ROOT
from inference import Predictor

RES = ROOT / "results"


def eval_new(pred, df):
    out = [pred.predict(t) for t in df["teks"]]
    df = df.copy()
    df["prediksi"] = [o["prediksi"] for o in out]
    df["teks_bersih"] = [o["teks_bersih"] for o in out]
    df["keyakinan"] = [o["p_" + o["prediksi"]] for o in out]
    return df


def main():
    uji = pd.read_csv(ROOT / "data" / "uji_baru.csv")
    preds = {v: Predictor(v) for v in ["v1", "v2"]}
    rows, per_item = [], uji[["id", "teks", "label"]].copy()
    for v, p in preds.items():
        test = pd.read_csv(RES / v / "prediksi_test.csv")
        r = eval_new(p, uji)
        per_item[f"pred_{v}"] = r["prediksi"]; per_item[f"bersih_{v}"] = r["teks_bersih"]
        rows.append(dict(versi=v, test_macro_f1=round(f1_score(test["label"], test["pred"], average="macro"), 4),
                         test_acc=round((test["label"] == test["pred"]).mean(), 4),
                         uji_baru_macro_f1=round(f1_score(r["label"], r["prediksi"], average="macro"), 4),
                         uji_baru_benar=f"{(r['label'] == r['prediksi']).sum()}/{len(r)}"))
        cm = confusion_matrix(test["label"], test["pred"], labels=LABELS)
        fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
        short = ["bersih", "kasar", "ujaran\nkebencian"]
        ax.set_xticks(range(3), short, fontsize=8); ax.set_yticks(range(3), short, fontsize=8)
        ax.set_xlabel("Prediksi", fontsize=9); ax.set_ylabel("Label asli", fontsize=9)
        ax.set_title(f"Confusion matrix test – model {v}", fontsize=10)
        fig.tight_layout(); fig.savefig(RES / v / "confusion_matrix.png"); plt.close(fig)
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(RES / "perbandingan_v1_v2.csv", index=False)
    per_item.to_csv(RES / "uji_baru_per_item.csv", index=False)
    print(cmp_.to_string(index=False))

    # --- analisis kesalahan pada test model v1 ---
    t1 = pd.read_csv(RES / "v1" / "prediksi_test.csv")
    err = t1[t1["label"] != t1["pred"]].copy()
    err["pasangan"] = err["label"] + " -> " + err["pred"]
    err["pasangan"].value_counts().to_csv(RES / "v1" / "jenis_kesalahan.csv")
    err.to_csv(RES / "v1" / "kesalahan_test.csv", index=False)
    print(err["pasangan"].value_counts())

    # --- waktu respons (pipeline online lengkap: validasi+anonimisasi+preprocessing+inferensi) ---
    sample = t1["Tweet"].sample(300, random_state=42).tolist()
    lat = {}
    for v, p in preds.items():
        p.predict("pemanasan")
        ms = []
        for s in sample:
            t0 = time.perf_counter(); p.predict(s); ms.append((time.perf_counter() - t0) * 1000)
        lat[v] = dict(n=len(ms), rata2_ms=round(statistics.mean(ms), 2), median_ms=round(statistics.median(ms), 2),
                      p95_ms=round(float(np.percentile(ms, 95)), 2), maks_ms=round(max(ms), 2))
    pd.DataFrame(lat).T.to_csv(RES / "waktu_respons.csv")
    print(pd.DataFrame(lat).T)


if __name__ == "__main__":
    main()
