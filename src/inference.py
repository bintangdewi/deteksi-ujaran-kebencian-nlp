"""Pipeline ONLINE: memuat artefak offline, validasi input, preprocessing yang sama, inferensi, log.

Tidak ada fit ulang di sini: vectorizer dan model hanya di-load dari models/<versi>/.
"""
import csv
import hashlib
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from preprocess import load_kamus, preprocess

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "log_demo.csv"
FEEDBACK_PATH = ROOT / "logs" / "feedback_corrections.csv"
MAX_CHARS = 500
LOG_FIELDS = ["log_id", "waktu", "versi_model", "status", "alasan", "teks_anonim", "teks_bersih",
              "n_token", "rasio_oov", "prediksi", "p_bersih", "p_kasar", "p_ujaran_kebencian",
              "waktu_respons_ms", "umpan_balik", "label_koreksi"]

RE_AT = re.compile(r"@\w+")
RE_LINK = re.compile(r"https?://\S+|www\.\S+")
RE_LONGNUM = re.compile(r"\d{8,}")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")

DESKRIPSI = {
    "bersih": "Tidak terdeteksi bahasa kasar maupun ujaran kebencian.",
    "kasar": "Mengandung bahasa kasar/makian, tetapi tidak menyerang individu atau kelompok.",
    "ujaran_kebencian": "Terindikasi menyerang atau merendahkan individu/kelompok. Prioritaskan untuk ditinjau.",
}


def anonymize(text):
    """Samarkan identitas sebelum diproses/dicatat: @username -> USER, tautan -> URL,
    email & angka >= 8 digit disamarkan. Format USER/URL sama dengan dataset latih."""
    t = RE_EMAIL.sub(" angkapanjang ", text)
    t = RE_AT.sub("USER", t)
    t = RE_LINK.sub("URL", t)
    t = RE_LONGNUM.sub("angkapanjang", t)
    return t


class Predictor:
    def __init__(self, version="v1"):
        mdir = ROOT / "models" / version
        self.version = version
        self.model = joblib.load(mdir / "model.joblib")
        self.labels = [v for _, v in sorted(json.load(open(mdir / "label_map.json")).items(), key=lambda kv: int(kv[0]))]
        self.config = json.load(open(mdir / "config.json", encoding="utf-8"))
        self.kamus = load_kamus(ROOT / self.config["kamus_alay"])
        self.vocab = self.model.named_steps["tfidf"].vocabulary_
        self.coef = self._coef()

    def _coef(self):
        clf = self.model.named_steps["clf"]
        if hasattr(clf, "coef_"):
            return clf.coef_
        if hasattr(clf, "calibrated_classifiers_"):
            return np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)
        return None

    def validate(self, text):
        """Mengembalikan (ok, alasan)."""
        if text is None or not str(text).strip():
            return False, "Input kosong. Masukkan satu tweet."
        if len(text) > MAX_CHARS:
            return False, f"Input terlalu panjang ({len(text)} karakter, maks {MAX_CHARS})."
        if not re.search(r"[A-Za-z]", text):
            return False, "Input tidak berisi kata (hanya angka/simbol/emoji)."
        return True, ""

    def predict(self, text):
        t0 = time.perf_counter()
        ok, reason = self.validate(text)
        if not ok:
            return dict(status="ditolak", alasan=reason, waktu_respons_ms=round((time.perf_counter() - t0) * 1000, 2))
        anon = anonymize(text)
        clean = preprocess(anon, self.kamus, self.config["preprocess_version"])
        toks = clean.split()
        uni = [w for w in toks]
        oov = sum(w not in self.vocab for w in uni) / max(len(uni), 1)
        proba = self.model.predict_proba([clean])[0]
        k = int(proba.argmax())
        warn = []
        if len(toks) < 3:
            warn.append("Teks sangat pendek; hasil kurang andal.")
        if oov > 0.5:
            warn.append(f"{oov:.0%} kata tidak dikenal model; hasil kurang andal.")
        out = dict(status="ok", alasan=" ".join(warn), teks_anonim=anon, teks_bersih=clean, n_token=len(toks),
                   rasio_oov=round(oov, 3), prediksi=self.labels[k],
                   **{f"p_{l}": round(float(p), 4) for l, p in zip(self.labels, proba)},
                   kata_berpengaruh=self.top_features(clean, k),
                   deskripsi=DESKRIPSI[self.labels[k]])
        out["waktu_respons_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out

    def top_features(self, clean, k, n=5):
        if self.coef is None:
            return []
        x = self.model.named_steps["tfidf"].transform([clean])
        idx = x.nonzero()[1]
        contrib = x.data * self.coef[k, idx]
        inv = {i: w for w, i in self.vocab.items()}
        order = np.argsort(-contrib)[:n]
        return [(inv[idx[i]], round(float(contrib[i]), 3)) for i in order if contrib[i] > 0]


def write_log(result, version, log_path=LOG_PATH):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {f: result.get(f, "") for f in LOG_FIELDS}
    row["log_id"] = uuid.uuid4().hex[:10]
    row["waktu"] = datetime.now().isoformat(timespec="seconds")
    row["versi_model"] = version
    new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row["log_id"]


def write_feedback(log_id, benar, label_koreksi="", log_path=LOG_PATH, fb_path=FEEDBACK_PATH):
    """Perbarui baris log dengan umpan balik; koreksi disalin ke feedback_corrections.csv."""
    with open(log_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    target = None
    for r in rows:
        if r["log_id"] == log_id:
            r["umpan_balik"] = "benar" if benar else "salah"
            r["label_koreksi"] = "" if benar else label_koreksi
            target = r
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS); w.writeheader(); w.writerows(rows)
    if target is not None and not benar and label_koreksi:
        new = not fb_path.exists()
        with open(fb_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["log_id", "waktu", "versi_model", "teks", "prediksi", "label_benar"])
            if new:
                w.writeheader()
            w.writerow(dict(log_id=log_id, waktu=target["waktu"], versi_model=target["versi_model"],
                            teks=target["teks_anonim"], prediksi=target["prediksi"], label_benar=label_koreksi))
    return target


if __name__ == "__main__":
    import sys
    p = Predictor(sys.argv[1] if len(sys.argv) > 1 else "v1")
    for s in sys.argv[2:] or ["@budi dasar kamu bodoh banget", "", "kesal banget macet terus"]:
        print(json.dumps(p.predict(s), ensure_ascii=False))
