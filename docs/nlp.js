/* Pipeline ONLINE versi web: port langsung dari src/preprocess.py dan src/inference.py.
 * Memuat model hasil ekspor (docs/model/*.json), tanpa melatih ulang.
 * Dipakai oleh index.html (browser) dan tests/parity_test.js (Node, cek kesamaan dengan Python). */
(function (root) {
  "use strict";
  const SPECIAL = ["mentionuser", "tautanurl", "emoji", "angkapanjang"];
  const MAX_CHARS = 500;
  const DESKRIPSI = {
    bersih: "Tidak terdeteksi bahasa kasar maupun ujaran kebencian.",
    kasar: "Mengandung bahasa kasar/makian, tetapi tidak menyerang individu atau kelompok.",
    ujaran_kebencian: "Terindikasi menyerang atau merendahkan individu/kelompok. Prioritaskan untuk ditinjau.",
  };
  const EMOJI_CLASS = "[\\u{1F300}-\\u{1FAFF}\\u{2600}-\\u{27BF}\\u{1F000}-\\u{1F2FF}\\u2764\\u2665\\u263a\\u2639][\\uFE0F\\u200d\\u{1F3FB}-\\u{1F3FF}]*";
  const RE_EMOJI = new RegExp(EMOJI_CLASS, "gu");
  const RE_EMOJI_RUN = new RegExp("(?:" + EMOJI_CLASS + ")+", "gu");
  const RE_BYTES = /(\\x[0-9a-fA-F]{2})+/g;
  const LEET = { "4": "a", "3": "e", "1": "i", "0": "o", "5": "s", "7": "t" };
  const RE_LEET = /(?<![a-z0-9])(?=[a-z0-9]*[a-z])(?=[a-z0-9]*[0-9])[a-z0-9]{3,}(?![a-z0-9])/g;
  const W = "[\\p{L}\\p{N}\\p{M}_]";               // padanan \w Unicode Python
  const RE_TOKEN = new RegExp(W + "+", "gu");
  const RE_USER = new RegExp("(?<!" + W + ")USER(?!" + W + ")", "gu");
  const RE_URL = new RegExp("(?<!" + W + ")URL(?!" + W + ")", "gu");
  const RE_RT = new RegExp("^RT(?!" + W + ")", "u");

  let EMOJI_TO_GROUP = {};

  function emojiTokens(text) {
    const toks = [];
    for (const m of text.matchAll(RE_EMOJI)) {
      const first = String.fromCodePoint(m[0].codePointAt(0));
      toks.push("emoji_" + (EMOJI_TO_GROUP[first] || "lain"));
    }
    if (!toks.length) toks.push("emoji_lain");
    return toks.filter((t, i) => i === 0 || t !== toks[i - 1]).join(" ");
  }
  function bytesToTokens(raw) {
    const hex = raw.split("\\x").slice(1).map((h) => parseInt(h, 16));
    let txt = "";
    try { txt = new TextDecoder("utf-8").decode(new Uint8Array(hex)); } catch (e) { txt = ""; }
    return " " + emojiTokens(txt) + " ";
  }

  function bersihkan(teks, version) {
    let t = String(teks);
    if (version === "v1") {
      t = t.replace(RE_BYTES, " emoji ");
    } else {
      t = t.replace(RE_BYTES, (m) => bytesToTokens(m));
      t = t.replace(RE_EMOJI_RUN, (m) => " " + emojiTokens(m) + " ");
    }
    t = t.replace(RE_USER, " mentionuser ");
    t = t.replace(RE_URL, " tautanurl ");
    t = t.replace(RE_RT, " ");
    t = t.toLowerCase().split("&amp;").join(" dan ");
    t = t.replace(/\\n/g, " ");
    t = t.replace(/#/g, " ");
    t = t.replace(/\p{Nd}{8,}/gu, " angkapanjang ");
    if (version !== "v1") t = t.replace(RE_LEET, (m) => m.replace(/[431057]/g, (c) => LEET[c]));
    t = t.replace(/([a-z])\1{2,}/g, "$1");
    if (version === "v1") {
      t = t.replace(/[^a-z0-9\s]/gu, " ");
    } else {
      t = t.replace(/emoji_([a-z]+)/g, "emojiQ$1");
      t = t.replace(/[^a-zQ0-9\s]/gu, " ");
      t = t.split("emojiQ").join("emoji_");
    }
    return t;
  }

  function preprocess(text, kamus, version) {
    const toks = bersihkan(text, version).split(/\s+/).filter(Boolean);
    return toks.map((w) => (Object.prototype.hasOwnProperty.call(kamus, w) ? kamus[w] : w))
      .join(" ").split(/\s+/).filter(Boolean).join(" ");
  }

  function anonymize(text) {
    return text
      .replace(new RegExp("(?<!" + W + ")[\\p{L}\\p{N}_.+-]+@[\\p{L}\\p{N}_-]+\\.[\\p{L}\\p{N}_.]*" + W, "gu"), " angkapanjang ")
      .replace(new RegExp("@" + W + "+", "gu"), "USER")
      .replace(/https?:\/\/\S+|www\.\S+/g, "URL")
      .replace(/\p{Nd}{8,}/gu, "angkapanjang");
  }

  function validate(text) {
    if (text == null || !String(text).trim()) return [false, "Input kosong. Masukkan satu tweet."];
    if (text.length > MAX_CHARS) return [false, `Input terlalu panjang (${text.length} karakter, maks ${MAX_CHARS}).`];
    if (!/[A-Za-z]/.test(text)) return [false, "Input tidak berisi kata (hanya angka/simbol/emoji)."];
    return [true, ""];
  }

  class Predictor {
    constructor(model, kamusData) {
      this.m = model;
      this.version = model.version;
      this.labels = model.labels;
      this.kamus = kamusData.kamus;
      this.index = new Map(model.vocab.map((t, i) => [t, i]));
      EMOJI_TO_GROUP = {};
      for (const [g, chars] of Object.entries(kamusData.emoji_groups)) for (const ch of chars) EMOJI_TO_GROUP[ch] = g;
    }
    vectorize(clean) {
      const toks = clean.match(RE_TOKEN) || [];
      const counts = new Map();
      const [lo, hi] = this.m.ngram_range;
      for (let n = lo; n <= hi; n++) {
        for (let i = 0; i + n <= toks.length; i++) {
          const g = toks.slice(i, i + n).join(" ");
          const j = this.index.get(g);
          if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
        }
      }
      const x = new Map();
      let norm = 0;
      for (const [j, c] of counts) {
        const v = (this.m.sublinear_tf ? 1 + Math.log(c) : c) * this.m.idf[j];
        x.set(j, v); norm += v * v;
      }
      norm = Math.sqrt(norm);
      if (norm > 0) for (const [j, v] of x) x.set(j, v / norm);
      return x;
    }
    proba(x) {
      const p = this.labels.map((_, k) => {
        let d = this.m.intercept[k];
        for (const [j, v] of x) d += v * this.m.coef[k][j];
        const [a, b] = this.m.calib[k];
        return 1 / (1 + Math.exp(a * d + b));
      });
      const s = p.reduce((u, v) => u + v, 0);
      return s > 0 ? p.map((v) => v / s) : p.map(() => 1 / p.length);
    }
    predict(text) {
      const t0 = performance.now();
      const [ok, reason] = validate(text);
      if (!ok) return { status: "ditolak", alasan: reason, waktu_respons_ms: +(performance.now() - t0).toFixed(2) };
      const anon = anonymize(text);
      const clean = preprocess(anon, this.kamus, this.m.config.preprocess_version);
      const toks = clean.split(" ").filter(Boolean);
      const oov = toks.filter((w) => !this.index.has(w)).length / Math.max(toks.length, 1);
      const x = this.vectorize(clean);
      const p = this.proba(x);
      const k = p.indexOf(Math.max(...p));
      const warn = [];
      if (toks.length < 3) warn.push("Teks sangat pendek; hasil kurang andal.");
      if (oov > 0.5) warn.push(`${Math.round(oov * 100)}% kata tidak dikenal model; hasil kurang andal.`);
      const contrib = [...x].map(([j, v]) => [this.m.vocab[j], v * this.m.coef[k][j]])
        .filter(([, c]) => c > 0).sort((a, b) => b[1] - a[1]).slice(0, 5);
      const out = {
        status: "ok", alasan: warn.join(" "), teks_anonim: anon, teks_bersih: clean, n_token: toks.length,
        rasio_oov: +oov.toFixed(3), prediksi: this.labels[k], kata_berpengaruh: contrib, deskripsi: DESKRIPSI[this.labels[k]],
      };
      this.labels.forEach((l, i) => (out["p_" + l] = +p[i].toFixed(4)));
      out.waktu_respons_ms = +(performance.now() - t0).toFixed(2);
      return out;
    }
  }

  const api = { Predictor, preprocess, anonymize, validate };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.NLP = api;
})(typeof window !== "undefined" ? window : globalThis);
