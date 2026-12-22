// node tests/parity_test.js  -> membandingkan docs/nlp.js dengan acuan Python
const fs = require("fs"), path = require("path");
const { Predictor } = require("../docs/nlp.js");
const root = path.join(__dirname, "..");
const ref = JSON.parse(fs.readFileSync(path.join(root, "tests/parity_expected.json")));
const kamus = JSON.parse(fs.readFileSync(path.join(root, "docs/model/kamus_alay.json")));
let allOk = true;
for (const v of ["v1", "v2"]) {
  const model = JSON.parse(fs.readFileSync(path.join(root, `docs/model/model_${v}.json`)));
  const p = new Predictor(model, kamus);
  let same = 0, cleanSame = 0, maxDiff = 0; const bad = [];
  ref.texts.forEach((t, i) => {
    const e = ref.expected[v][i], r = p.predict(t);
    const ok = r.status === e.status && (r.status !== "ok" || r.prediksi === e.prediksi);
    if (ok) same++; else bad.push([t.slice(0, 80), e.prediksi, r.prediksi]);
    if (r.status !== "ok" || r.teks_bersih === e.teks_bersih) cleanSame++;
    else if (bad.length < 8) bad.push(["CLEAN", e.teks_bersih.slice(0, 80), r.teks_bersih.slice(0, 80)]);
    if (r.status === "ok") for (const l of ["bersih", "kasar", "ujaran_kebencian"]) maxDiff = Math.max(maxDiff, Math.abs(r["p_" + l] - e["p_" + l]));
  });
  console.log(`${v}: label sama ${same}/${ref.texts.length}, teks bersih sama ${cleanSame}/${ref.texts.length}, selisih probabilitas maks ${maxDiff.toFixed(5)}`);
  bad.slice(0, 8).forEach((b) => console.log("   ", JSON.stringify(b)));
  if (same !== ref.texts.length) allOk = false;
}
process.exit(allOk ? 0 : 1);
