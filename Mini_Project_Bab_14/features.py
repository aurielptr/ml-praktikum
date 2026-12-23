"""
features.py - Feature engineering untuk prediksi hasil laga sepakbola internasional.

Dipakai SAMA PERSIS oleh notebook, train_model.py, dan app.py (mencegah train-serve skew).
Semua fitur dihitung dari data SEBELUM laga berlangsung (tidak ada kebocoran data):
Elo rating dan performa 5 laga terakhir di-update SETELAH fitur laga itu dicatat.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

ELO_AWAL = 1500
KEUNTUNGAN_KANDANG = 100      # bonus Elo untuk tuan rumah (hanya di lapangan non-netral)
JENDELA_FORM = 5              # jumlah laga terakhir untuk menghitung form
MIN_LAGA_FORM = 3             # minimal laga agar form dianggap valid (selain itu NaN -> diimputasi)

TURNAMEN_BESAR = {
    'FIFA World Cup', 'UEFA Euro', 'Copa América', 'African Cup of Nations',
    'AFC Asian Cup', 'Gold Cup', 'Confederations Cup', 'CONCACAF Championship',
    'Oceania Nations Cup',
}

KATEGORI_TURNAMEN = {          # label di aplikasi -> bobot (K-factor Elo)
    'Persahabatan (Friendly)': 20,
    'Lainnya (Nations League, dll.)': 30,
    'Kualifikasi': 40,
    'Turnamen besar (Piala Dunia, Euro, Copa, dll.)': 60,
}

FITUR = [
    'elo_home', 'elo_away', 'selisih_elo',
    'poin_home', 'poin_away', 'selisih_poin',
    'gf_home', 'ga_home', 'gf_away', 'ga_away', 'selisih_gol',
    'neutral', 'bobot_turnamen',
]


def bobot_turnamen(nama):
    """K-factor Elo berdasarkan pentingnya turnamen."""
    if nama == 'Friendly':
        return 20
    if 'qualification' in str(nama).lower():
        return 40
    if nama in TURNAMEN_BESAR:
        return 60
    return 30


def _ringkas(dq):
    """Rata-rata poin, gol dicetak, gol kebobolan dari deque laga terakhir."""
    if len(dq) < MIN_LAGA_FORM:
        return np.nan, np.nan, np.nan
    a = np.asarray(dq, dtype=float)
    return a[:, 2].mean(), a[:, 0].mean(), a[:, 1].mean()


def _selisih_gol(gf_h, ga_h, gf_a, ga_a):
    return (gf_h - ga_h) - (gf_a - ga_a)


def fitur_dari_state(elo_h, elo_a, form_h, form_a, neutral, bobot):
    """Susun satu baris fitur dari state tim (dipakai notebook, training, DAN aplikasi)."""
    poin_h, gf_h, ga_h = form_h
    poin_a, gf_a, ga_a = form_a
    return {
        'elo_home': elo_h, 'elo_away': elo_a, 'selisih_elo': elo_h - elo_a,
        'poin_home': poin_h, 'poin_away': poin_a, 'selisih_poin': poin_h - poin_a,
        'gf_home': gf_h, 'ga_home': ga_h, 'gf_away': gf_a, 'ga_away': ga_a,
        'selisih_gol': _selisih_gol(gf_h, ga_h, gf_a, ga_a),
        'neutral': float(neutral), 'bobot_turnamen': float(bobot),
    }


def bangun_fitur(df):
    """
    Hitung fitur per laga secara kronologis.

    Return
    ------
    data  : DataFrame (date, home_team, away_team, tournament, FITUR..., home_win)
    state : dict {tim: {elo, poin, gf, ga, n_laga, laga_terakhir}} kondisi TERBARU tiap tim
    """
    d = df.dropna(subset=['home_score', 'away_score']).copy()
    d['date'] = pd.to_datetime(d['date'])
    d = d.sort_values('date', kind='stable').reset_index(drop=True)
    d['neutral'] = d['neutral'].astype(str).str.upper().eq('TRUE')

    elo = defaultdict(lambda: float(ELO_AWAL))
    riwayat = defaultdict(lambda: deque(maxlen=JENDELA_FORM))   # (gf, ga, poin)
    jumlah, terakhir = defaultdict(int), {}
    baris = []

    for r in d.itertuples(index=False):
        h, a = r.home_team, r.away_team
        gh, ga = int(r.home_score), int(r.away_score)
        k = bobot_turnamen(r.tournament)

        elo_h, elo_a = elo[h], elo[a]
        f = fitur_dari_state(elo_h, elo_a, _ringkas(riwayat[h]), _ringkas(riwayat[a]), r.neutral, k)
        f['home_win'] = int(gh > ga)
        baris.append(f)

        # ---- update state SETELAH fitur dicatat ----
        dr = elo_h - elo_a + (0 if r.neutral else KEUNTUNGAN_KANDANG)
        harap_h = 1 / (1 + 10 ** (-dr / 400))
        hasil_h = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
        gd = abs(gh - ga)
        g = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        delta = k * g * (hasil_h - harap_h)
        elo[h], elo[a] = elo_h + delta, elo_a - delta

        riwayat[h].append((gh, ga, 3 if gh > ga else 1 if gh == ga else 0))
        riwayat[a].append((ga, gh, 3 if ga > gh else 1 if gh == ga else 0))
        for t in (h, a):
            jumlah[t] += 1
            terakhir[t] = r.date

    data = pd.concat([d[['date', 'home_team', 'away_team', 'tournament']],
                      pd.DataFrame(baris)], axis=1)

    state = {}
    for t in elo:
        poin, gf, ga = _ringkas(riwayat[t])
        state[t] = {
            'elo': round(elo[t], 1),
            'poin': None if np.isnan(poin) else round(float(poin), 3),
            'gf': None if np.isnan(gf) else round(float(gf), 3),
            'ga': None if np.isnan(ga) else round(float(ga), 3),
            'n_laga': int(jumlah[t]),
            'laga_terakhir': str(pd.Timestamp(terakhir[t]).date()),
        }
    return data, state
