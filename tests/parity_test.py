"""Membuat acuan Python untuk dicek oleh tests/parity_test.js (kesamaan aplikasi web vs Python)."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inference import Predictor
texts = pd.read_csv(ROOT / "data/processed/test.csv")["Tweet"].tolist()
texts += pd.read_csv(ROOT / "data/uji_baru.csv")["teks"].tolist()
texts += pd.read_csv(ROOT / "logs/log_demo.csv")["teks_anonim"].fillna("").tolist()
texts += ["", "   ", "!!! 123", "Hubungi 081234567890 atau budi@mail.com @andi http://x.co/a", "RT @user: b4ngs4t 😡😡 #kesal"]
out = {}
for v in ["v1", "v2"]:
    p = Predictor(v)
    out[v] = [{k: r.get(k) for k in ["status", "teks_bersih", "prediksi", "p_bersih", "p_kasar", "p_ujaran_kebencian"]}
              for r in (p.predict(t) for t in texts)]
json.dump({"texts": texts, "expected": out}, open(ROOT / "tests/parity_expected.json", "w"), ensure_ascii=False)
print(len(texts), "teks acuan")
