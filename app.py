from pathlib import Path

import joblib
import numpy as np
import pandas as pd


GAYA = """
<style>
:root {
    --tinta: #231936;
    --teks-sekunder: #594f68;
    --ungu: #56368b;
    --garis: #e2dceb;
    --ungu-muda: #f2edf9;
    --putih: #fff;
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at top, #ece4f9 0, #f7f5fb 39rem);
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stMainBlockContainer"] {
    max-width: 75rem;
    padding: 3.1rem 2rem 2.6rem;
}
.hero-estimasi {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    padding: clamp(1.7rem, 4vw, 2.65rem);
    border-radius: 1.35rem;
    margin-bottom: .55rem;
    background: linear-gradient(120deg, #241734 12%, #351f50 68%, #503577);
    box-shadow: 0 12px 34px #35264a29;
}
.hero-estimasi h1 {
    position: relative;
    color: #fff;
    margin: .4rem 0 .7rem;
    padding: 0;
    max-width: 15ch;
    font-size: clamp(2rem, 4.7vw, 3.9rem);
    line-height: 1.02;
    letter-spacing: -.05em;
}
.hero-estimasi .konteks {
    position: relative;
    margin: 0;
    color: #e0eec0;
    font-size: .84rem;
    font-weight: 650;
    letter-spacing: .11em;
    text-transform: uppercase;
}
.hero-estimasi .pengantar {
    position: relative;
    max-width: 37ch;
    margin: 0;
    color: #e7dff0;
    font-size: 1.04rem;
    line-height: 1.5;
}
.motif {
    pointer-events: none;
    position: absolute;
    inset: 0 0 0 auto;
    width: min(42%, 24rem);
    mask-image: linear-gradient(to right, transparent, #000 62%);
    background-image:
        radial-gradient(circle at 86% 18%, #d9ef8040 0 3px, transparent 4px),
        radial-gradient(circle at 65% 45%, #eee2ff62 0 5px, transparent 6px),
        radial-gradient(circle at 98% 100%, #d9ef80a6 0 10%, transparent 10.4%),
        repeating-radial-gradient(circle at 98% 100%, transparent 0 24px,
            #e9d9ff52 25px, transparent 26px 43px);
}
[data-testid="stForm"], .st-key-panel-hasil, .st-key-panel-model {
    background: var(--putih);
    border: 1px solid var(--garis);
    border-radius: 1.1rem;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 5px 20px #35264a0c;
}
[data-testid="stForm"] h3, .st-key-panel-hasil h3, .st-key-panel-model h3 {
    padding: 0;
    margin: 0;
    font-size: 1.38rem;
    letter-spacing: -.025em;
}
[data-testid="stForm"] [data-testid="stCaptionContainer"],
.st-key-panel-hasil [data-testid="stCaptionContainer"],
.st-key-panel-model [data-testid="stCaptionContainer"] {
    color: var(--teks-sekunder);
    opacity: 1;
}
[data-testid="stCaptionContainer"] p {
    color: inherit;
}
[data-testid="stForm"] [data-testid="stWidgetLabel"] p {
    font-weight: 600;
}
[data-testid="stForm"] [data-baseweb="input"],
[data-testid="stForm"] [data-baseweb="select"] > div {
    min-height: 2.75rem;
    border-radius: .65rem;
    border: 1px solid #d8d0e4;
}
[data-testid="stForm"] [data-testid="stCheckbox"] label {
    min-height: 2.75rem;
}
[data-testid="stFormSubmitButton"] button {
    min-height: 2.85rem;
    border-radius: .7rem;
    font-weight: 700;
    transition: background-color .16s, box-shadow .16s;
}
[data-testid="stFormSubmitButton"] button:hover {
    background: #43256f;
    border-color: #43256f;
    color: #fff;
    box-shadow: 0 3px 10px #56368b50;
}
[data-testid="stForm"] :is(button, input, [role="combobox"]):focus-visible {
    outline: 2px solid var(--ungu);
    outline-offset: 2px;
}
.st-key-panel-hasil {
    background: linear-gradient(142deg, #f3ecfc, #fbf9fe 82%);
}
.st-key-panel-hasil [data-testid="stMetricLabel"] p {
    color: var(--teks-sekunder);
}
.st-key-panel-hasil [data-testid="stMetricValue"] {
    font-size: clamp(2.25rem, 4vw, 3.5rem);
    line-height: 1.1;
    letter-spacing: -.04em;
    font-weight: 750;
    color: var(--ungu);
    font-variant-numeric: tabular-nums;
}
.st-key-panel-hasil .hasil-kosong {
    color: var(--teks-sekunder);
    margin: 0;
    min-height: 5rem;
    display: grid;
    align-items: center;
}
.label-bagian {
    border-top: 1px solid var(--garis);
    margin: .05rem 0 -.6rem;
    padding-top: .6rem;
    font-weight: 650;
    color: var(--tinta);
}
.metrik-model {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: .55rem;
    margin: 0;
}
.metrik-model div {
    min-width: 0;
    background: var(--ungu-muda);
    border-radius: .68rem;
    padding: .7rem .8rem;
}
.metrik-model dt {
    color: var(--teks-sekunder);
    font-size: .8rem;
}
.metrik-model dd {
    margin: .15rem 0 0;
    color: var(--tinta);
    font-size: clamp(1.15rem, 2vw, 1.5rem);
    font-weight: 720;
    font-variant-numeric: tabular-nums;
}
.metrik-model small {
    font-size: .7em;
    white-space: nowrap;
}
@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] {
        padding: 3.1rem 1rem 2rem;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-panel-hasil) {
        flex-direction: column;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-panel-hasil)
        > [data-testid="stColumn"] {
        width: 100%;
        min-width: 0;
        flex: auto;
    }
    .hero-estimasi {
        border-radius: .95rem;
    }
    .motif {
        opacity: .5;
    }
    [data-testid="stForm"], .st-key-panel-hasil, .st-key-panel-model {
        padding: 1rem;
    }
    .st-key-status-listing [data-testid="stHorizontalBlock"] {
        gap: .35rem;
    }
}
@media (prefers-reduced-motion: reduce) {
    [data-testid="stFormSubmitButton"] button { transition: none; }
}
</style>
"""


def siapkan_fitur(data, bundle):
    """Ubah atribut listing menjadi kolom model dalam urutan pelatihan."""
    fitur = data.copy()
    fitur["log_price"] = np.log1p(fitur.pop("discounted_price"))
    fitur["log_reviews"] = np.log1p(fitur.pop("total_reviews"))
    for kolom, kategori in bundle["kategori"].items():
        if not fitur[kolom].isin(kategori).all():
            raise ValueError(f"Nilai {kolom} tidak dikenal model.")
        fitur[kolom] = pd.Categorical(fitur[kolom], categories=kategori)
    fitur = pd.get_dummies(
        fitur, columns=list(bundle["kategori"]), drop_first=True, dtype=int
    )
    return fitur.loc[:, bundle["kolom_model"]]


def prediksi_unit(data, bundle):
    fitur = siapkan_fitur(data, bundle)
    return np.expm1(bundle["model"].predict(fitur))


def angka_id(nilai, desimal=0):
    return f"{nilai:,.{desimal}f}".translate(str.maketrans(",.", ".,"))


def tampilkan_aplikasi():
    import streamlit as st

    @st.cache_resource
    def muat_model():
        return joblib.load(Path(__file__).with_name("model_penjualan.joblib"))

    st.set_page_config(page_title="Estimasi Pembelian Amazon", layout="wide")
    st.html(GAYA)
    st.html("""
        <header class="hero-estimasi">
            <span class="motif" aria-hidden="true"></span>
            <p class="konteks">Elektronik Amazon</p>
            <h1>Estimasi pembelian bulanan</h1>
            <p class="pengantar">Perkirakan angka pembelian bulan lalu dari harga,
                ulasan, dan atribut listing produk.</p>
        </header>
    """)

    bundle = muat_model()
    kategori = bundle["kategori"]["product_category"]
    badge = bundle["kategori"]["badge"]
    contoh = bundle["contoh"]
    kiri, kanan = st.columns([3, 2], gap="medium")

    with kiri:
        with st.form("atribut_produk", border=False):
            st.subheader("Atribut produk")
            st.caption("Coba contoh dari data uji atau isi atribut listing sendiri.")
            baris1a, baris1b = st.columns(2)
            harga = baris1a.number_input(
                "Harga setelah diskon (USD)", min_value=0.01,
                value=contoh["discounted_price"], step=1.00, format="%.2f",
            )
            diskon = baris1b.number_input(
                "Diskon (%)", min_value=0.0, max_value=100.0,
                value=contoh["discount_percentage"], step=1.0, format="%.2f",
            )
            baris2a, baris2b = st.columns(2)
            rating = baris2a.number_input(
                "Rating produk (1–5)", min_value=1.0, max_value=5.0,
                value=contoh["product_rating"], step=0.1, format="%.1f",
            )
            ulasan = baris2b.number_input(
                "Jumlah ulasan", min_value=0, value=contoh["total_reviews"], step=1,
            )
            baris3a, baris3b = st.columns(2)
            pilihan_kategori = baris3a.selectbox(
                "Kategori produk", kategori, index=kategori.index(contoh["product_category"])
            )
            pilihan_badge = baris3b.selectbox(
                "Badge listing", badge, index=badge.index(contoh["badge"])
            )
            st.html('<p class="label-bagian">Status listing</p>')
            with st.container(key="status-listing"):
                status_a, status_b, status_c = st.columns(3)
                sponsor = status_a.checkbox("Sponsored", value=bool(contoh["is_sponsored"]))
                kupon = status_b.checkbox("Ada kupon", value=bool(contoh["has_coupon"]))
                keranjang = status_c.checkbox(
                    "Add to cart tersedia", value=bool(contoh["buy_box"])
                )
            kirim = st.form_submit_button(
                "Hitung estimasi", type="primary", use_container_width=True
            )

    with kanan:
        with st.container(key="panel-hasil"):
            st.subheader("Hasil estimasi")
            if kirim:
                input_produk = pd.DataFrame([{
                    "discounted_price": harga,
                    "discount_percentage": diskon,
                    "product_rating": rating,
                    "total_reviews": ulasan,
                    "product_category": pilihan_kategori,
                    "badge": pilihan_badge,
                    "is_sponsored": int(sponsor),
                    "has_coupon": int(kupon),
                    "buy_box": int(keranjang),
                }])
                unit = float(prediksi_unit(input_produk, bundle)[0])
                st.session_state["hasil_estimasi"] = (unit, pilihan_kategori)

            if "hasil_estimasi" in st.session_state:
                unit, kategori_hasil = st.session_state["hasil_estimasi"]
                st.metric("Perkiraan pembelian bulan lalu", f"{angka_id(unit)} unit")
                st.caption(f"Kategori {kategori_hasil}")
            else:
                st.html('<p class="hasil-kosong">Hasil muncul setelah estimasi dihitung.</p>')

        with st.container(key="panel-model"):
            st.subheader("Evaluasi model")
            st.caption(bundle["nama"])
            st.html(f"""
                <dl class="metrik-model">
                    <div><dt>R² uji (log)</dt><dd>{angka_id(bundle['r2_uji'], 3)}</dd></div>
                    <div><dt>MAE uji</dt><dd>{angka_id(bundle['mae_uji'], 1)}
                        <small>unit</small></dd></div>
                </dl>
            """)
            st.caption(
                "MAE mengukur rata-rata selisih absolut prediksi terhadap angka pembelian tercatat."
            )
            with st.expander("Batas penggunaan model"):
                st.write(
                    "Model memakai data listing Agustus 2025. Badge dan ulasan dapat "
                    "mencerminkan pembelian yang sudah terjadi, sehingga prediksi ini "
                    "perlu dibaca sebagai estimasi atas angka yang tercatat."
                )


if __name__ == "__main__":
    tampilkan_aplikasi()
