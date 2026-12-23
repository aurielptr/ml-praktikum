"""
KickOff Predictor - aplikasi Streamlit untuk memprediksi peluang tim tuan rumah menang
pada laga sepakbola internasional. Jalankan:  streamlit run app.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import FITUR, KATEGORI_TURNAMEN, fitur_dari_state

BASE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title='KickOff Predictor', page_icon='⚽', layout='centered')


# ------------------------------------------------------------------ memuat artefak
@st.cache_resource(show_spinner='Memuat model...')
def muat_model():
    path = os.path.join(BASE, 'model_sepakbola.pkl')
    try:
        return joblib.load(path)
    except Exception:                      # mis. beda versi scikit-learn -> latih ulang otomatis
        import train_model
        with st.spinner('Versi library berbeda, melatih ulang model (±1-2 menit)...'):
            train_model.main()
        return joblib.load(path)


@st.cache_data
def muat_json(nama):
    with open(os.path.join(BASE, nama), encoding='utf-8') as f:
        return json.load(f)


model = muat_model()
stats = muat_json('team_stats.json')
metrik = muat_json('metrik.json')

# hanya tim yang masih aktif (laga sejak 2022) dan punya riwayat memadai
AKTIF = sorted(t for t, s in stats.items() if s['laga_terakhir'] >= '2022-01-01' and s['n_laga'] >= 30)


def nilai(x):
    return np.nan if x is None else x


def form_tim(t):
    s = stats[t]
    return (nilai(s['poin']), nilai(s['gf']), nilai(s['ga']))


def prediksi(home, away, neutral, bobot):
    f = fitur_dari_state(stats[home]['elo'], stats[away]['elo'], form_tim(home), form_tim(away), neutral, bobot)
    return float(model.predict_proba(pd.DataFrame([f])[FITUR])[0, 1])


# ------------------------------------------------------------------ tampilan
st.title('⚽ KickOff Predictor')
st.caption('Prediksi peluang tim tuan rumah menang di laga internasional, berbasis Elo rating & form 5 laga terakhir.')

tab1, tab2, tab3, tab4 = st.tabs(['🔮 Prediksi', '🏆 Kekuatan Tim', '📊 Performa Model', 'ℹ️ Tentang'])

with tab1:
    c1, c2 = st.columns(2)
    idx_h = AKTIF.index('Indonesia') if 'Indonesia' in AKTIF else 0
    idx_a = AKTIF.index('Thailand') if 'Thailand' in AKTIF else 1
    home = c1.selectbox('Tim tuan rumah (tim pertama)', AKTIF, index=idx_h)
    away = c2.selectbox('Tim tamu (tim kedua)', AKTIF, index=idx_a)
    turnamen = st.selectbox('Jenis pertandingan', list(KATEGORI_TURNAMEN), index=2)
    netral = st.checkbox('Lapangan netral (tidak ada keuntungan kandang)', value=False)

    if home == away:
        st.warning('Pilih dua tim yang berbeda.')
    elif st.button('Prediksi sekarang', type='primary', width='stretch'):
        p = prediksi(home, away, netral, KATEGORI_TURNAMEN[turnamen])
        st.subheader(f'{home} vs {away}')
        m1, m2 = st.columns(2)
        m1.metric(f'Peluang {home} menang', f'{p:.1%}')
        m2.metric('Peluang seri / kalah', f'{1 - p:.1%}')
        st.progress(p)

        if p >= 0.65:
            st.success(f'**{home}** diunggulkan cukup jelas.')
        elif p >= 0.50:
            st.info(f'**{home}** sedikit lebih diunggulkan, laga cenderung ketat.')
        elif p >= 0.35:
            st.info(f'Laga ketat: **{away}** sedikit lebih diunggulkan atau berpeluang seri.')
        else:
            st.warning(f'**{away}** diunggulkan: peluang {home} menang kecil.')

        tabel = pd.DataFrame({
            'Elo': [stats[home]['elo'], stats[away]['elo']],
            'Rata-rata poin (5 laga)': [stats[home]['poin'], stats[away]['poin']],
            'Gol dicetak (5 laga)': [stats[home]['gf'], stats[away]['gf']],
            'Gol kebobolan (5 laga)': [stats[home]['ga'], stats[away]['ga']],
            'Laga terakhir': [stats[home]['laga_terakhir'], stats[away]['laga_terakhir']],
        }, index=[home, away])
        st.dataframe(tabel, width='stretch')
        st.caption('Model memprediksi **tuan rumah menang vs bukan menang** (seri digabung dengan kalah). '
                   'Ini peluang statistik dari riwayat hasil, bukan kepastian: cedera, taktik, dan faktor lain tidak dimodelkan.')

with tab2:
    st.subheader('Peringkat Elo tim aktif')
    n = st.slider('Tampilkan top', 5, 50, 20)
    rank = (pd.DataFrame({'Tim': AKTIF, 'Elo': [stats[t]['elo'] for t in AKTIF]})
            .sort_values('Elo', ascending=False).head(n).reset_index(drop=True))
    rank.index += 1
    st.bar_chart(rank.set_index('Tim')['Elo'], horizontal=True)
    st.dataframe(rank, width='stretch')
    st.caption('Elo dihitung dari seluruh laga internasional sejak 1872 dan diperbarui sampai laga terakhir di dataset.')

with tab3:
    st.subheader('Evaluasi pada data uji')
    st.write(f"Data uji: **{metrik['n_test']:,}** laga terbaru ({metrik['periode_test'][0]} s.d. {metrik['periode_test'][1]}); "
             f"data latih: **{metrik['n_train']:,}** laga sebelumnya. Model terpilih: **{metrik['terbaik']}**.")
    tbl = pd.DataFrame(metrik['metrik']).T.drop(columns='param')
    tbl.columns = ['Akurasi', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'Log-loss']
    st.dataframe(tbl.style.format('{:.4f}').highlight_max(axis=0, color='#1f6f3a'), width='stretch')
    st.caption('Pembanding: menebak "tuan rumah selalu menang" hanya mencapai akurasi ±48%. '
               'Kriteria pemilihan model: ROC-AUC, lalu akurasi.')

with tab4:
    st.markdown("""
**KickOff Predictor** adalah mini project end-to-end Machine Learning (Bab 14) yang mengikuti 6 fase **CRISP-DM**:

1. **Business Understanding**: memprediksi apakah tuan rumah menang di laga internasional.
2. **Data Understanding**: ±50 ribu laga tim nasional 1872-2026 ([martj42/international_results](https://github.com/martj42/international_results)).
3. **Data Preparation**: split kronologis 80/20, imputasi & scaling di dalam Pipeline.
4. **Modeling**: Logistic Regression, Random Forest, Gradient Boosting + GridSearchCV (TimeSeriesSplit).
5. **Evaluation**: akurasi, precision, recall, F1, ROC-AUC, log-loss.
6. **Deployment**: aplikasi Streamlit ini.

**Fitur:** Elo rating, rata-rata poin/gol dalam 5 laga terakhir, selisih antar tim, lapangan netral, dan bobot turnamen.
Fungsi fitur yang dipakai aplikasi **sama persis** dengan saat training (`features.py`).
""")
