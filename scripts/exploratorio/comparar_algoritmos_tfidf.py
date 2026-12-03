"""
scripts/exploratorio/comparar_algoritmos_tfidf.py

Pedido do orientador: testar outros algoritmos além do Naive Bayes sobre
as MESMAS features do baseline (TF-IDF, max_features e ngram_range do
config). Random Forest nos 39 atributos linguísticos já existe em
src/modeling/train_classifiers_features.py — aqui é sobre o TF-IDF.

Pra cada algoritmo mede:
  - F1 macro na validação, treinando com todas as fontes;
  - leave-one-source-out: treina sem a fonte X, mede o acerto na fonte X
    da validação (mesma lógica de scripts/exploratorio/ablacao_leave_one_source_out.py).
A pergunta é se o confundimento fonte/idade depende do algoritmo ou é do
dado — não só "qual tem o maior F1".

Usa só treino + validação (teste reservado).

Uso:
    python scripts/exploratorio/comparar_algoritmos_tfidf.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_algoritmos/comparacao_algoritmos.txt
      outputs/results/tfidf_algoritmos/comparacao_algoritmos.csv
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
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import TODAS_FONTES  # noqa: E402  (lista única de fontes, v0.2.0)
ALGORITMOS = {
    "Naive Bayes": lambda: MultinomialNB(),
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
    "SVM linear": lambda: LinearSVC(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
}
OUT_DIR = Path("outputs/results/tfidf_algoritmos")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"train: {len(train):,} | val: {len(val):,}")

    # "todas" = treino completo; depois uma rodada por fonte excluída.
    # O vetorizador é ajustado uma vez por rodada e reaproveitado por todos os algoritmos.
    rodadas = [("todas", train)] + [(f, train[train["source"] != f]) for f in TODAS_FONTES]
    resultados = {nome: {} for nome in ALGORITMOS}

    for rodada, tr in rodadas:
        vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        X_tr = vec.fit_transform(tr["text_model"].astype(str))
        y_tr = tr["underage"].astype(int)
        va = val if rodada == "todas" else val[val["source"] == rodada]
        X_va, y_va = vec.transform(va["text_model"].astype(str)), va["underage"].astype(int).to_numpy()

        for nome, fabrica in ALGORITMOS.items():
            t = time.perf_counter()
            pred = fabrica().fit(X_tr, y_tr).predict(X_va)
            if rodada == "todas":
                resultados[nome]["f1_val"] = f1_score(y_va, pred, average="macro")
            else:
                resultados[nome][f"loso_{rodada}"] = float((pred == y_va).mean())
            print(f"  [{rodada:22s}] {nome:20s} ({time.perf_counter() - t:.0f}s)")

    df = pd.DataFrame(resultados).T
    df["loso_media"] = df[[f"loso_{f}" for f in TODAS_FONTES]].mean(axis=1)
    df = df[["f1_val", "loso_media"] + [f"loso_{f}" for f in TODAS_FONTES]]
    df.index.name = "algoritmo"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "comparacao_algoritmos.csv")
    rel = [
        "Comparação de algoritmos sobre TF-IDF",
        f"max_features={max_features:,}, ngram_range={ngram_range} | treino {len(train):,} | validação {len(val):,}",
        "f1_val     = F1 macro na validação, treino com todas as fontes",
        "loso_<X>   = acerto na fonte X da validação quando X fica fora do treino",
        "loso_media = média das 6 rodadas",
        "",
        df.to_string(float_format="%.4f"),
    ]
    (OUT_DIR / "comparacao_algoritmos.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/comparacao_algoritmos.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
