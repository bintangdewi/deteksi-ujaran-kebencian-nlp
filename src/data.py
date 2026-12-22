"""Memuat dataset, membuat label 3 kelas, deduplikasi, dan split 80/10/10 (sama seperti UTS)."""
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocess import preprocess, load_kamus

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEED = 42
LABELS = ["bersih", "kasar", "ujaran_kebencian"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def make_label(row):
    if row["HS"] == 1:
        return "ujaran_kebencian"
    if row["Abusive"] == 1:
        return "kasar"
    return "bersih"


def load_raw():
    df = pd.read_csv(RAW / "re_dataset.csv", encoding="latin-1")
    df["label"] = df.apply(make_label, axis=1)
    df["row_id"] = range(len(df))
    return df


def build_splits(version="v1"):
    """Mengembalikan (train, val, test). Split ditentukan oleh teks hasil preprocessing v1
    agar ID split identik dengan UTS; kolom `clean` berisi teks versi yang diminta."""
    kamus = load_kamus(RAW / "new_kamusalay.csv")
    df = load_raw()
    df["clean_v1"] = df["Tweet"].apply(lambda t: preprocess(t, kamus, "v1"))
    # konflik anotasi: teks bersih sama, label berbeda -> buang semua
    n_label = df.groupby("clean_v1")["label"].nunique()
    conflict = n_label[n_label > 1].index
    df = df[~df["clean_v1"].isin(conflict) & (df["clean_v1"].str.strip() != "")]
    df = df.drop_duplicates("clean_v1").reset_index(drop=True)
    train, temp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp["label"], random_state=SEED)
    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(a["clean_v1"]) & set(b["clean_v1"]), "kebocoran teks antar split"
    out = []
    for part in (train, val, test):
        part = part.copy()
        part["clean"] = part["clean_v1"] if version == "v1" else part["Tweet"].apply(lambda t: preprocess(t, kamus, version))
        part["y"] = part["label"].map(LABEL2ID)
        out.append(part.reset_index(drop=True))
    return out, len(conflict)


def export_splits():
    (tr, va, te), nconf = build_splits("v1")
    out = ROOT / "data" / "processed"; out.mkdir(parents=True, exist_ok=True)
    cols = ["row_id", "Tweet", "clean", "label", "y"]
    for name, part in [("train", tr), ("val", va), ("test", te)]:
        part[cols].to_csv(out / f"{name}.csv", index=False)
    json.dump(dict(seed=SEED, catatan="row_id = nomor baris (0-based) pada data/raw/re_dataset.csv",
                   train=tr["row_id"].tolist(), val=va["row_id"].tolist(), test=te["row_id"].tolist()),
              open(out / "split_indices.json", "w"))
    return tr, va, te, nconf


if __name__ == "__main__":
    tr, va, te, nconf = export_splits()
    print("konflik teks:", nconf)
    print(len(tr), len(va), len(te), len(tr) + len(va) + len(te))
    for p in (tr, va, te):
        print(p["label"].value_counts().to_dict())
