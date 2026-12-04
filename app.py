from datetime import date
from html import escape
import json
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
[data-testid="stSidebar"] {
    background: #f3eef9;
    border-right: 1px solid var(--garis);
}
[data-testid="stSidebarNav"] a {
    border-radius: .55rem;
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: #e8dcf5;
    color: #402963;
}
.identitas-proyek {
    padding: .9rem .85rem;
    border-top: 1px solid var(--garis);
    color: var(--teks-sekunder);
    font-size: .87rem;
}
.identitas-proyek strong {
    display: block;
    color: var(--tinta);
    font-size: .98rem;
    margin-bottom: .2rem;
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
    max-width: 55ch;
    margin: 0;
    color: #e7dff0;
    font-size: 1.04rem;
    line-height: 1.5;
}
.judul-halaman {
    border-bottom: 1px solid var(--garis);
    padding: .2rem 0 1rem;
    margin-bottom: .5rem;
}
.judul-halaman h1 {
    font-size: clamp(1.85rem, 3.5vw, 3.1rem);
    letter-spacing: -.045em;
    line-height: 1.05;
    padding: 0;
    margin: 0 0 .55rem;
}
.judul-halaman p {
    color: var(--teks-sekunder);
    margin: 0;
    max-width: 65ch;
}
.stat-utama {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .8rem;
    margin: 0 0 .35rem;
}
.stat-utama div {
    min-width: 0;
    padding: .85rem .9rem;
    background: #fff;
    border: 1px solid var(--garis);
    border-radius: .85rem;
}
.stat-utama dt {
    color: var(--teks-sekunder);
    font-size: .82rem;
    line-height: 1.3;
}
.stat-utama dd {
    margin: .25rem 0 0;
    color: var(--ungu);
    font-size: clamp(1.22rem, 2.4vw, 1.8rem);
    font-weight: 750;
    line-height: 1.1;
    overflow-wrap: anywhere;
    font-variant-numeric: tabular-nums;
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
[data-testid="stForm"], .st-key-panel-hasil, .st-key-panel-model, .st-key-langkah-proyek {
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
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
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
    .stat-utama {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: .6rem;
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


def muat_model():
    return joblib.load(Path(__file__).with_name("model_penjualan.joblib"))


def muat_ringkasan():
    path = Path(__file__).with_name("ringkasan_proyek.json")
    return json.loads(path.read_text(encoding="utf-8"))


def kepala_halaman(st, judul, deskripsi):
    st.html(f"""
        <header class="judul-halaman">
            <h1>{escape(judul)}</h1>
            <p>{escape(deskripsi)}</p>
        </header>
    """)


def angka_utama(st, isi):
    kartu = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(nilai)}</dd></div>"
        for label, nilai in isi
    )
    st.html(f'<dl class="stat-utama">{kartu}</dl>')


def grafik_batang(st, data, label, nilai, judul_sumbu, *, urutan=None, info=(), format_sumbu="~s"):
    import altair as alt

    grafik = alt.Chart(data).mark_bar(
        color="#7950a6", cornerRadiusEnd=5, size=14,
    ).encode(
        x=alt.X(field=nilai, type="quantitative", title=judul_sumbu,
                axis=alt.Axis(format=format_sumbu)),
        y=alt.Y(field=label, type="nominal", title=None,
                sort=urutan if urutan is not None else "-x",
                axis=alt.Axis(labelLimit=185)),
        tooltip=[
            alt.Tooltip(field=label, type="nominal", title=label),
            alt.Tooltip(field=nilai, type="quantitative", title=judul_sumbu, format=",.2f"),
            *(alt.Tooltip(field=kolom, type="quantitative", title=kolom, format=",.0f")
              for kolom in info),
        ],
    ).properties(height=max(175, len(data) * 30 + 58), background="transparent").configure_axis(
        labelColor="#594f68", titleColor="#594f68", gridColor="#e2dceb",
    ).configure_view(stroke=None)
    st.altair_chart(grafik, use_container_width=True, theme=None)


def tampilkan_ringkasan(st, bundle, laporan, prediksi_page, analisis_page):
    data = laporan["data"]
    pilihan_utama = laporan["kategori"][0]
    st.html("""
        <header class="hero-estimasi">
            <span class="motif" aria-hidden="true"></span>
            <p class="konteks">Elektronik Amazon</p>
            <h1>Estimasi pembelian bulanan</h1>
            <p class="pengantar">Lihat pola pembelian yang ditampilkan Amazon dan
                perkirakan angkanya untuk satu listing produk elektronik.</p>
        </header>
    """)
    angka_utama(st, [
        ("Listing setelah pembersihan", angka_id(data["listing"])),
        ("Kategori produk", angka_id(data["kategori"])),
        ("Data uji", angka_id(data["uji"])),
        ("R² uji (log)", angka_id(bundle["r2_uji"], 3)),
    ])
    kiri, kanan = st.columns([3, 2], gap="large")
    with kiri:
        st.subheader("Kategori dengan total pembelian tertinggi")
        lima = pd.DataFrame(laporan["kategori"][:5]).rename(
            columns={"kelompok": "Kategori", "total": "Total", "listing": "Jumlah listing"}
        )
        grafik_batang(st, lima, "Kategori", "Total", "Unit tercatat", info=("Jumlah listing",))
        st.caption(
            f"{pilihan_utama['kelompok']} menempati urutan pertama dengan "
            f"{angka_id(pilihan_utama['total'])} unit tercatat dalam sampel bersih."
        )
        st.page_link(analisis_page, label="Lihat analisis data", icon=":material/arrow_forward:")

    with kanan, st.container(key="langkah-proyek"):
        st.subheader("Coba satu listing")
        st.write(
            "Masukkan harga, rating, dan atribut listing untuk memperoleh estimasi "
            "jumlah pembelian bulan lalu."
        )
        st.page_link(prediksi_page, label="Buka formulir prediksi", icon=":material/arrow_forward:")
        st.caption(f"Model yang digunakan · {bundle['nama']}")


def tampilkan_prediksi(st, bundle, evaluasi_page):
    kepala_halaman(
        st, "Prediksi pembelian",
        "Perkirakan angka pembelian bulan lalu dari harga, ulasan, dan atribut listing.",
    )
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
            st.page_link(evaluasi_page, label="Lihat evaluasi lengkap", icon=":material/arrow_forward:")


def tampilkan_evaluasi(st, bundle, laporan):
    kepala_halaman(
        st, "Evaluasi Model",
        "Perbandingan model pada data uji yang sama dan pola galat dari model yang dipakai aplikasi.",
    )
    skor = pd.DataFrame(laporan["skor_model"]).set_index("model")
    unggul = skor.loc[bundle["nama"]]
    angka_utama(st, [
        ("R² uji (log)", angka_id(unggul["r2_uji"], 3)),
        ("MAE uji", f"{angka_id(unggul['mae'], 1)} unit"),
        ("RMSE uji", f"{angka_id(unggul['rmse'], 1)} unit"),
        ("MdAPE uji", f"{angka_id(unggul['mdape'], 1)}%"),
    ])
    st.subheader("Perbandingan pada data uji")
    st.write(
        "Gradient Boosting dipilih berdasarkan R² validasi silang pada data latih. "
        f"Evaluasi berikut memakai {angka_id(laporan['data']['uji'])} listing uji."
    )
    st.dataframe(
        skor.rename_axis("Model").reset_index(),
        hide_index=True,
        use_container_width=True,
        column_config={
            "r2_latih": st.column_config.NumberColumn("R² latih (log)", format="%.3f"),
            "r2_uji": st.column_config.NumberColumn("R² uji (log)", format="%.3f"),
            "mae": st.column_config.NumberColumn("MAE (unit)", format="%.1f"),
            "rmse": st.column_config.NumberColumn("RMSE (unit)", format="%.1f"),
            "mdape": st.column_config.NumberColumn("MdAPE (%)", format="%.1f"),
        },
    )
    st.caption(
        "R² dihitung pada skala log. MAE dan RMSE dihitung setelah prediksi "
        "dikembalikan ke skala unit. MdAPE adalah median galat persentase absolut."
    )
    galat, fitur = st.tabs(["Galat prediksi", "Kontribusi fitur"])
    with galat:
        st.subheader("Galat rata-rata menurut pembelian aktual")
        tabel_galat = pd.DataFrame(laporan["galat"]).rename(
            columns={"kelompok": "Pembelian aktual", "mae": "MAE", "listing": "Jumlah listing", "bias": "Bias"}
        )
        grafik_batang(
            st, tabel_galat, "Pembelian aktual", "MAE", "Rata-rata galat absolut (unit)",
            urutan=tabel_galat["Pembelian aktual"].tolist(), info=("Jumlah listing",),
        )
        st.dataframe(
            tabel_galat[["Pembelian aktual", "Jumlah listing", "MAE", "Bias"]],
            hide_index=True, use_container_width=True,
            column_config={
                "MAE": st.column_config.NumberColumn("MAE (unit)", format="%.1f"),
                "Bias": st.column_config.NumberColumn("Bias (unit)", format="%.1f"),
            },
        )
        st.caption("Bias dihitung sebagai prediksi dikurangi aktual. Bias negatif berarti model cenderung meremehkan angka pembelian.")
    with fitur:
        st.subheader("Fitur yang membantu prediksi")
        kontribusi = pd.DataFrame(laporan["fitur"])
        label_fitur = {
            "log_reviews": "Jumlah ulasan (log)", "log_price": "Harga diskon (log)",
            "product_rating": "Rating produk", "discount_percentage": "Persentase diskon",
            "is_sponsored": "Status Sponsored", "has_coupon": "Kupon", "buy_box": "Add to cart",
        }
        kontribusi["Fitur"] = kontribusi["fitur"].map(
            lambda nama: label_fitur.get(
                nama, nama.replace("product_category_", "Kategori · ").replace("badge_", "Badge · ")
            )
        )
        grafik_batang(
            st, kontribusi, "Fitur", "delta_r2", "Penurunan R² saat fitur diacak", format_sumbu=".2f"
        )
        st.caption("Penurunan R² mengukur kontribusi prediktif pada data uji. Angka ini tidak mengukur dampak kausal.")


def tampilkan_analisis(st, laporan):
    kepala_halaman(
        st, "Analisis Data",
        "Jelajahi data listing bersih berdasarkan kategori produk, status iklan, diskon, dan badge.",
    )
    tab_kategori, tab_iklan, tab_diskon, tab_badge = st.tabs(
        ["Kategori", "Iklan", "Diskon", "Badge"]
    )
    with tab_kategori:
        st.subheader("Pembelian menurut kategori")
        kategori = pd.DataFrame(laporan["kategori"])
        metrik = st.radio(
            "Ukuran pembelian", ["Total pembelian", "Median per listing"], horizontal=True
        )
        nilai = "total" if metrik == "Total pembelian" else "median"
        peringkat = kategori.sort_values(nilai, ascending=False).rename(
            columns={"kelompok": "Kategori", "listing": "Jumlah listing"}
        )
        grafik_batang(st, peringkat, "Kategori", nilai, f"{metrik} (unit)", info=("Jumlah listing",))
        st.dataframe(
            peringkat.rename(columns={"total": "Total unit", "median": "Median unit"}),
            hide_index=True, use_container_width=True,
        )
        st.caption(
            "Total menjumlahkan angka pembelian tercatat di setiap listing sampel. "
            "Median memperlihatkan besarnya pembelian pada listing tipikal dalam kategori."
        )
    with tab_iklan:
        st.subheader("Listing organik dan Sponsored")
        promosi = pd.DataFrame(laporan["promosi"]).rename(
            columns={"kelompok": "Status iklan", "listing": "Jumlah listing"}
        )
        grafik_batang(st, promosi, "Status iklan", "median", "Median pembelian (unit)",
                      info=("Jumlah listing",))
        st.dataframe(
            promosi.rename(columns={"total": "Total unit", "median": "Median unit"}),
            hide_index=True, use_container_width=True,
        )
        st.caption("Jumlah listing kedua kelompok berbeda. Selisih median saja tidak membuktikan dampak iklan.")
    with tab_diskon:
        st.subheader("Pembelian menurut rentang diskon")
        diskon = pd.DataFrame(laporan["diskon"]).rename(
            columns={"kelompok": "Rentang diskon", "listing": "Jumlah listing"}
        )
        grafik_batang(st, diskon, "Rentang diskon", "median", "Median pembelian (unit)",
                      urutan=diskon["Rentang diskon"].tolist(), info=("Jumlah listing",))
        st.caption(
            f"Korelasi Spearman diskon dan pembelian sebesar {angka_id(laporan['diskon_spearman'], 3)}. "
            "Ini menunjukkan hubungan positif yang lemah pada data listing."
        )
    with tab_badge:
        st.subheader("Perbandingan badge listing")
        badge = pd.DataFrame(laporan["badge"]).rename(
            columns={
                "kelompok": "Badge", "listing": "Jumlah listing",
                "rating": "Median rating", "ulasan": "Median ulasan", "median": "Median pembelian (unit)",
            }
        )
        st.dataframe(badge, hide_index=True, use_container_width=True)
        st.caption("Badge dapat mencerminkan pembelian yang sudah terjadi. Bandingkan median bersama ukuran tiap kelompok.")


def tampilkan_tentang(st, laporan):
    data = laporan["data"]
    kepala_halaman(
        st, "Tentang Proyek",
        "Proyek praktikum analisis data untuk memahami variasi pembelian produk elektronik di Amazon.",
    )
    st.subheader("Data dan target")
    awal = date.fromisoformat(data["awal"])
    akhir = date.fromisoformat(data["akhir"])
    st.write(
        f"Sumber analisis adalah berkas `amazon_products_sales_data_cleaned.csv` dengan "
        f"{angka_id(data['baris_csv'])} baris awal dan data yang dikumpulkan pada "
        f"{awal:%d/%m/%Y}–{akhir:%d/%m/%Y}. Target `purchased_last_month` adalah "
        "jumlah pembelian bulan lalu sebagaimana ditampilkan Amazon pada listing."
    )
    st.subheader("Alur analisis")
    st.markdown(
        "1. Pilih satu observasi per judul listing, dengan prioritas pada observasi yang memiliki target.\n"
        "2. Buang observasi yang tidak lengkap, transformasikan harga serta ulasan, "
        "dan encode kategori serta status listing.\n"
        f"3. Latih model pada {angka_id(data['latih'])} listing dan ukur performa pada "
        f"{angka_id(data['uji'])} listing uji.\n"
        "4. Sajikan model terpilih dan ringkasan analisis melalui Streamlit."
    )
    st.subheader("Batas interpretasi")
    st.markdown(
        f"- Sekitar {angka_id(data['target_kosong_pct'], 2)}% baris awal tidak memiliki angka pembelian. "
        f"Nilai minimum yang terlihat pada sampel model adalah {angka_id(data['target_min'])} unit.\n"
        "- Badge dan jumlah ulasan dapat mencerminkan pembelian yang sudah terjadi.\n"
        "- Model menjelaskan pola pada sampel listing dan periode tersebut. Pengujian "
        "lintas periode diperlukan untuk memperkirakan kinerja pada data baru."
    )


def tampilkan_aplikasi():
    import streamlit as st

    st.set_page_config(page_title="Estimasi Pembelian Amazon", layout="wide")
    st.html(GAYA)
    bundle = st.cache_resource(muat_model)()
    laporan = st.cache_data(muat_ringkasan)()
    evaluasi_page = st.Page(
        lambda: tampilkan_evaluasi(st, bundle, laporan), title="Evaluasi Model",
        icon=":material/query_stats:", url_path="evaluasi",
    )
    analisis_page = st.Page(
        lambda: tampilkan_analisis(st, laporan), title="Analisis Data",
        icon=":material/bar_chart:", url_path="analisis-data",
    )
    prediksi_page = st.Page(
        lambda: tampilkan_prediksi(st, bundle, evaluasi_page), title="Prediksi",
        icon=":material/calculate:", url_path="prediksi",
    )
    ringkasan_page = st.Page(
        lambda: tampilkan_ringkasan(st, bundle, laporan, prediksi_page, analisis_page),
        title="Ringkasan", icon=":material/space_dashboard:", default=True,
    )
    tentang_page = st.Page(
        lambda: tampilkan_tentang(st, laporan), title="Tentang Proyek",
        icon=":material/info:", url_path="tentang",
    )
    halaman = st.navigation(
        {"Navigasi": [ringkasan_page, prediksi_page, evaluasi_page, analisis_page, tentang_page]},
        expanded=True,
    )
    st.sidebar.html("""
        <div class="identitas-proyek">
            <strong>Elektronik Amazon</strong>
            Estimasi pembelian bulanan
        </div>
    """)
    halaman.run()


if __name__ == "__main__":
    tampilkan_aplikasi()
