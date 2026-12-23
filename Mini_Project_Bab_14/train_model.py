"""
train_model.py - Training & tuning 3 algoritma, pilih model terbaik, simpan artefak untuk Streamlit.

Jalankan:  python train_model.py
Output  :  model_sepakbola.pkl, metrik.json, team_stats.json
"""
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FITUR, bangun_fitur

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'Data', 'results.csv')
MULAI_MODELING = '2000-01-01'   # Elo dihitung dari 1872 (warm-up), modeling memakai laga >= 2000
UJI_FRAKSI = 0.2


def pipe(clf, scale=True):
    langkah = [('imp', SimpleImputer(strategy='median'))]
    if scale:
        langkah.append(('sc', StandardScaler()))
    return Pipeline(langkah + [('clf', clf)])


def main():
    df = pd.read_csv(DATA)
    data, state = bangun_fitur(df)
    data = data[data['date'] >= MULAI_MODELING].reset_index(drop=True)

    # split KRONOLOGIS: 80% laga awal = train, 20% laga terbaru = test
    n_train = int(len(data) * (1 - UJI_FRAKSI))
    train, test = data.iloc[:n_train], data.iloc[n_train:]
    X_train, y_train = train[FITUR], train['home_win']
    X_test, y_test = test[FITUR], test['home_win']
    print(f'Train: {X_train.shape} ({train.date.min().date()} - {train.date.max().date()})')
    print(f'Test : {X_test.shape} ({test.date.min().date()} - {test.date.max().date()})')

    cv = TimeSeriesSplit(n_splits=5)
    models = {
        'Logistic Regression': (pipe(LogisticRegression(max_iter=2000, class_weight='balanced')),
                                {'clf__C': [0.01, 0.1, 1, 10]}),
        'Random Forest': (pipe(RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1), scale=False),
                          {'clf__n_estimators': [200], 'clf__max_depth': [6, 10],
                           'clf__min_samples_leaf': [5, 20]}),
        'Gradient Boosting': (pipe(HistGradientBoostingClassifier(random_state=42, class_weight='balanced'), scale=False),
                              {'clf__learning_rate': [0.03, 0.1], 'clf__max_depth': [3, None],
                               'clf__max_iter': [100, 200]}),
    }

    hasil, laporan = {}, {}
    for nama, (est, grid) in models.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring='f1', n_jobs=-1).fit(X_train, y_train)
        yp, pr = gs.predict(X_test), gs.predict_proba(X_test)[:, 1]
        hasil[nama] = gs
        laporan[nama] = {
            'akurasi': accuracy_score(y_test, yp), 'precision': precision_score(y_test, yp),
            'recall': recall_score(y_test, yp), 'f1': f1_score(y_test, yp),
            'roc_auc': roc_auc_score(y_test, pr), 'log_loss': log_loss(y_test, pr), 'param': str(gs.best_params_),
        }
        m = laporan[nama]
        print(f"{nama:20s} | F1 CV {gs.best_score_:.4f} | test: akurasi {m['akurasi']:.4f} "
              f"recall {m['recall']:.4f} F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f}")

    # prioritas: ROC-AUC (kualitas probabilitas, bebas threshold), lalu akurasi
    terbaik = max(laporan, key=lambda n: (laporan[n]['roc_auc'], laporan[n]['akurasi']))
    print('Model terbaik:', terbaik)

    joblib.dump(hasil[terbaik].best_estimator_, os.path.join(BASE, 'model_sepakbola.pkl'))
    with open(os.path.join(BASE, 'metrik.json'), 'w') as f:
        json.dump({'terbaik': terbaik, 'metrik': laporan, 'n_data': int(len(data)),
                   'n_train': int(len(train)), 'n_test': int(len(test)),
                   'periode_test': [str(test.date.min().date()), str(test.date.max().date())]}, f, indent=2)
    with open(os.path.join(BASE, 'team_stats.json'), 'w') as f:
        json.dump(state, f, ensure_ascii=False)
    print('Tersimpan: model_sepakbola.pkl, metrik.json, team_stats.json')


if __name__ == '__main__':
    main()
