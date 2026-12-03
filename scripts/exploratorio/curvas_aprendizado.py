"""
scripts/exploratorio/curvas_aprendizado.py

Curvas de aprendizado de cada algoritmo: treina com frações crescentes do
treino (2% ... 100%) e mede acurácia e log-loss no próprio treino e na
validação. NB, Random Forest e SVM não treinam por épocas (não têm "train
loss" ao longo do treino como o transformer); a curva de aprendizado é o
equivalente pra ver como cada um se comporta — se decora o treino
(treino ~1.0, validação bem abaixo) ou se ainda melhoraria com mais dado.

Duas famílias de features:
  - TF-IDF (max_features/ngram_range do config): Naive Bayes, Regressão
    Logística, SVM linear, Random Forest (mesmos hiperparâmetros de
    scripts/exploratorio/comparar_algoritmos_tfidf.py);
  - 39 atributos linguísticos: Regressão Logística (com StandardScaler) e
    Random Forest (mesmos de src/modeling/train_classifiers_features.py).

O SVM linear não dá probabilidade, então não tem log-loss (fica vazio).
Usa só treino + validação (teste reservado).

Uso:
    python scripts/exploratorio/curvas_aprendizado.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/curvas_aprendizado/curvas_aprendizado.csv
      (gráficos: scripts/exploratorio/gerar_graficos.py)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.extract_features import FEATURE_COLUMNS  # noqa: E402

SEED = 42
FRACOES = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
ALGORITMOS = {
    "tfidf": {
        "Naive Bayes": lambda: MultinomialNB(),
        "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
        "SVM linear": lambda: LinearSVC(random_state=SEED),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
    },
    "atributos": {
        "Regressão Logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
    },
}
OUT_PATH = Path("outputs/results/curvas_aprendizado/curvas_aprendizado.csv")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def medir(clf, X, y) -> tuple:
    acc = accuracy_score(y, clf.predict(X))
    ll = log_loss(y, clf.predict_proba(X)) if hasattr(clf, "predict_proba") else np.nan
    return acc, ll


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    y_val = val["underage"].astype(int).to_numpy()

    linhas = []
    for frac in FRACOES:
        tr = train if frac == 1.0 else train.groupby("underage", group_keys=False).sample(frac=frac, random_state=SEED)
        y_tr = tr["underage"].astype(int).to_numpy()

        vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        X = {
            "tfidf": (vec.fit_transform(tr["text_model"].astype(str)), vec.transform(val["text_model"].astype(str))),
            "atributos": (tr[FEATURE_COLUMNS], val[FEATURE_COLUMNS]),
        }
        for features, algos in ALGORITMOS.items():
            X_tr, X_va = X[features]
            for nome, fabrica in algos.items():
                clf = fabrica().fit(X_tr, y_tr)
                acc_tr, ll_tr = medir(clf, X_tr, y_tr)
                acc_va, ll_va = medir(clf, X_va, y_val)
                linhas.append({"features": features, "algoritmo": nome, "fracao": frac, "n_treino": len(tr),
                               "acc_treino": acc_tr, "acc_val": acc_va, "logloss_treino": ll_tr, "logloss_val": ll_va})
                print(f"  {frac:>5.0%} ({len(tr):>6,}) {features:9s} {nome:20s} "
                      f"acc treino {acc_tr:.3f} | val {acc_va:.3f}  ({time.perf_counter() - t0:.0f}s)")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_csv(OUT_PATH, index=False)
    print(f"\n💾 {OUT_PATH}  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
