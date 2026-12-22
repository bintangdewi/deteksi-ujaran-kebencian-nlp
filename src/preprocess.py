"""Aturan preprocessing tweet (dipakai sama persis di tahap offline dan online).

Versi:
- v1 : aturan UTS, disalin apa adanya dari notebook UTS
       (Project_UTS_NLP_UjaranKebencian.ipynb, fungsi bersihkan/normalisasi/preprocess).
- v2 : perbaikan hasil siklus umpan balik UAS, di atas aturan v1:
       (a) emoji Unicode asli (yang diketik pengguna di aplikasi) ikut dikenali,
           tidak lagi terbuang sebagai tanda baca;
       (b) emoji diubah menjadi nama kelompoknya (emoji_tertawa, emoji_marah, ...);
       (c) angka pengganti huruf di dalam kata dinormalkan
           (4nj1ng -> anjing, b4ngs4t -> bangsat, t0l0l -> tolol).
"""
import re

import pandas as pd

SPECIAL_TOKENS = ["mentionuser", "tautanurl", "emoji", "angkapanjang"]

# ---- kelompok emoji (dipakai v2) -------------------------------------------
EMOJI_GROUPS = {
    "tertawa": "😂🤣😆😁😄😃😅😹😜😝😛🤪",
    "senang": "😊🙂😀☺😉😎🤗👍👌🙏👏💪✌🎉😇🤩",
    "cinta": "❤😍😘🥰💕💖💗💓💞💘💙💚💛💜🧡😻♥",
    "marah": "😡😠🤬👿💢😤👊🔪",
    "sedih": "😭😢😞😔😟☹🙁😩😫😿💔😥😓",
    "ejek": "😏🙄😒🖕🤭😼🤡💩🐷🐒🐶🐵",
    "jijik": "🤮🤢😷",
    "kaget": "😱😨😰😳😲😮😯🙀",
}
EMOJI_TO_GROUP = {ch: g for g, chars in EMOJI_GROUPS.items() for ch in chars}

RE_UNICODE_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\u2764\u2665\u263a\u2639]"
    "[\uFE0F\u200d\U0001F3FB-\U0001F3FF]*"
)
RE_UNICODE_EMOJI_RUN = re.compile("(?:" + RE_UNICODE_EMOJI.pattern + ")+")
LEET = str.maketrans({"4": "a", "3": "e", "1": "i", "0": "o", "5": "s", "7": "t"})
RE_LEET_WORD = re.compile(r"(?<![a-z0-9])(?=[a-z0-9]*[a-z])(?=[a-z0-9]*[0-9])[a-z0-9]{3,}(?![a-z0-9])")


def load_kamus(path):
    """Sama dengan UTS: baris kosong dibuang, entri ganda -> yang pertama dipakai,
    token khusus dikeluarkan dari kamus."""
    kamus = pd.read_csv(path, encoding="latin-1", header=None, names=["alay", "baku"]).dropna().drop_duplicates("alay")
    k = dict(zip(kamus.alay.str.lower().str.strip(), kamus.baku.str.lower().str.strip()))
    for w in SPECIAL_TOKENS:
        k.pop(w, None)
    return k


# ---------------------------------------------------------------- v1 (UTS)
def bersihkan_v1(teks):
    t = str(teks)
    t = re.sub(r'(\\x[0-9a-fA-F]{2})+', ' emoji ', t)   # byte emoji tertulis sebagai teks
    t = re.sub(r'\bUSER\b', ' mentionuser ', t)
    t = re.sub(r'\bURL\b', ' tautanurl ', t)
    t = re.sub(r'^RT\b', ' ', t)
    t = t.lower().replace('&amp;', ' dan ')
    t = re.sub(r'\\n', ' ', t)                            # baris baru yang tertulis sebagai teks
    t = re.sub(r'#', ' ', t)
    t = re.sub(r'\d{8,}', ' angkapanjang ', t)
    t = re.sub(r'([a-z])\1{2,}', r'\1', t)                # bangsaaat -> bangsat
    t = re.sub(r'[^a-z0-9\s]', ' ', t)                    # buang tanda baca
    return t


# ---------------------------------------------------------------- v2 (UAS)
def _emoji_tokens(text):
    toks = ["emoji_" + EMOJI_TO_GROUP.get(m.group(0)[0], "lain") for m in RE_UNICODE_EMOJI.finditer(text)]
    toks = toks or ["emoji_lain"]
    return " ".join(t for i, t in enumerate(toks) if i == 0 or t != toks[i - 1])


def _bytes_to_tokens(m):
    raw = m.group(0)
    try:
        txt = bytes(int(h, 16) for h in raw.split("\\x")[1:]).decode("utf-8", errors="ignore")
    except ValueError:
        txt = ""
    return " " + _emoji_tokens(txt) + " "


def bersihkan_v2(teks):
    t = str(teks)
    t = re.sub(r'(\\x[0-9a-fA-F]{2})+', _bytes_to_tokens, t)               # byte emoji -> emoji_<kelompok>
    t = RE_UNICODE_EMOJI_RUN.sub(lambda m: " " + _emoji_tokens(m.group(0)) + " ", t)  # emoji Unicode asli
    t = re.sub(r'\bUSER\b', ' mentionuser ', t)
    t = re.sub(r'\bURL\b', ' tautanurl ', t)
    t = re.sub(r'^RT\b', ' ', t)
    t = t.lower().replace('&amp;', ' dan ')
    t = re.sub(r'\\n', ' ', t)
    t = re.sub(r'#', ' ', t)
    t = re.sub(r'\d{8,}', ' angkapanjang ', t)
    t = RE_LEET_WORD.sub(lambda m: m.group(0).translate(LEET), t)          # angka pengganti huruf
    t = re.sub(r'([a-z])\1{2,}', r'\1', t)
    t = re.sub(r'emoji_([a-z]+)', r'emojiQ\1', t)                           # lindungi token emoji_xxx
    t = re.sub(r'[^a-zQ0-9\s]', ' ', t)
    t = t.replace('emojiQ', 'emoji_')
    return t


def normalisasi(tokens, kamus):
    return ' '.join(kamus.get(w, w) for w in tokens).split()   # padanan bisa lebih dari satu kata


def preprocess(text, kamus, version="v1"):
    """Mengubah satu tweet mentah menjadi teks bersih (token dipisah spasi)."""
    if text is None:
        return ""
    bersih = bersihkan_v1(text) if version == "v1" else bersihkan_v2(text)
    return ' '.join(normalisasi(bersih.split(), kamus))


if __name__ == "__main__":
    from pathlib import Path
    k = load_kamus(Path(__file__).resolve().parents[1] / "data/raw/new_kamusalay.csv")
    print(len(k))
    for s in ["RT USER: loe tuh bego bgt sihhh!!! \\xf0\\x9f\\x98\\x82 URL", "USER 4nj1ng lu 😂😂", "dasar b4ngs4t, \\xf0\\x9f\\x98\\xa1"]:
        print("v1:", preprocess(s, k, "v1"))
        print("v2:", preprocess(s, k, "v2"))
