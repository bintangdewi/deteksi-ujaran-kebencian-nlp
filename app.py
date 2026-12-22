"""Aplikasi online: deteksi ujaran kebencian & bahasa kasar pada tweet berbahasa Indonesia.

Jalankan:  streamlit run app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from inference import LOG_PATH, Predictor, write_feedback, write_log  # noqa: E402

LABELS = ["bersih", "kasar", "ujaran_kebencian"]
WARNA = {"bersih": "#2e7d32", "kasar": "#ef6c00", "ujaran_kebencian": "#c62828"}
MODELS = sorted(p.name for p in (Path(__file__).parent / "models").iterdir() if (p / "model.joblib").exists())

st.set_page_config(page_title="Deteksi Ujaran Kebencian", page_icon="🛡️", layout="centered")


@st.cache_resource
def load(version):
    return Predictor(version)


with st.sidebar:
    st.header("Model")
    version = st.selectbox("Versi model", MODELS, index=len(MODELS) - 1)
    pred = load(version)
    cfg = pred.config
    st.caption(f"Klasifier: **{cfg['classifier']}** (C={cfg['C']})  \n"
               f"Preprocessing: **{cfg['preprocess_version']}**  \n"
               f"Fitur TF-IDF: {cfg['n_features']:,}  \n"
               f"Macro-F1 test: **{cfg['test_macro_f1']}**")
    st.caption("Log disimpan tanpa identitas: @username, tautan, email, dan angka panjang disamarkan.")

st.title("🛡️ Deteksi Ujaran Kebencian & Bahasa Kasar")
st.write("Untuk moderator konten: tempel satu tweet berbahasa Indonesia, model menandai **bersih**, "
         "**kasar** (makian tanpa menyerang), atau **ujaran_kebencian** (menyerang individu/kelompok).")

tab_pred, tab_log = st.tabs(["Prediksi", "Log & umpan balik"])

with tab_pred:
    text = st.text_area("Tweet", height=110, placeholder="contoh: @budi kesal banget macet terus 😤", key="tweet")
    if st.button("Periksa tweet", type="primary"):
        res = pred.predict(text)
        res["log_id"] = write_log(res, version)
        st.session_state["last"] = res
        st.session_state["fb_done"] = False

    res = st.session_state.get("last")
    if res:
        if res["status"] == "ditolak":
            st.error(f"⚠️ {res['alasan']}")
        else:
            lab = res["prediksi"]
            st.markdown(f"<div style='padding:14px;border-radius:8px;background:{WARNA[lab]};color:white;"
                        f"font-size:22px;font-weight:600'>{lab.replace('_', ' ').upper()} "
                        f"&nbsp;·&nbsp; {res['p_' + lab]:.0%}</div>", unsafe_allow_html=True)
            st.write(res["deskripsi"])
            if res["alasan"]:
                st.warning(res["alasan"])
            st.bar_chart(pd.DataFrame({"probabilitas": [res[f"p_{l}"] for l in LABELS]}, index=LABELS),
                         horizontal=True, height=170)
            c1, c2 = st.columns(2)
            c1.metric("Waktu respons", f"{res['waktu_respons_ms']:.1f} ms")
            c2.metric("Kata tak dikenal", f"{res['rasio_oov']:.0%}")
            with st.expander("Detail pemrosesan"):
                st.code(res["teks_bersih"], language=None)
                if res["kata_berpengaruh"]:
                    st.write("Kata paling berpengaruh untuk label ini:",
                             ", ".join(f"`{w}`" for w, _ in res["kata_berpengaruh"]))

            st.divider()
            st.subheader("Apakah label ini benar?")
            if st.session_state.get("fb_done"):
                st.success("Terima kasih, umpan balik tersimpan.")
            else:
                ok = st.radio("Penilaian", ["Benar", "Salah"], horizontal=True, key=f"r_{res['log_id']}")
                koreksi = ""
                if ok == "Salah":
                    koreksi = st.selectbox("Label yang benar", [l for l in LABELS if l != lab], key=f"s_{res['log_id']}")
                if st.button("Kirim umpan balik"):
                    write_feedback(res["log_id"], ok == "Benar", koreksi)
                    st.session_state["fb_done"] = True
                    st.rerun()

with tab_log:
    if LOG_PATH.exists():
        log = pd.read_csv(LOG_PATH)
        okd = log[log["status"] == "ok"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Permintaan", len(log))
        c2.metric("Ditolak", int((log["status"] == "ditolak").sum()))
        c3.metric("Rata-rata respons", f"{okd['waktu_respons_ms'].mean():.1f} ms" if len(okd) else "-")
        c4.metric("Dikoreksi", int((log["umpan_balik"] == "salah").sum()))
        st.dataframe(log[["waktu", "versi_model", "status", "teks_anonim", "prediksi", "waktu_respons_ms",
                          "umpan_balik", "label_koreksi"]].iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada log.")
