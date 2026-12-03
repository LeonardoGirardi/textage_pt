"""
scripts/artigo/ic_idade_na_fonte.py

Intervalo de confiança (95%) da ROC-AUC dos experimentos de idade dentro do
mesmo gênero textual no B2W-Reviews e no Discurso & Gramática.

Refaz os mesmos modelos de scripts/artigo/experimento_b2w_idade_real.py e
scripts/artigo/experimento_dg_idade_real.py (TF-IDF + Naive Bayes, distribuição
natural e treino balanceado com a mesma semente) e reamostra a validação por
bootstrap agrupado pelo group_id (autor, informante), para que entradas do
mesmo autor saiam ou entrem juntas.

Uso:
    python scripts/artigo/ic_idade_na_fonte.py

Lê: data/final/textage_pt_splits.csv
Gera: outputs/results/tfidf_naive_bayes/ic_idade_na_fonte.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import MultinomialNB

SEED = 42
N_BOOT = 2000
FONTES = ["B2W-Reviews", "Discurso & Gramática"]


def treinar(train: pd.DataFrame, ngram_range, max_features):
    vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    clf = MultinomialNB().fit(vec.fit_transform(train["text_model"].astype(str)), train["underage"].astype(int))
    return vec, clf


def balancear(train: pd.DataFrame) -> pd.DataFrame:
    # mesma subamostragem dos scripts originais: a classe mais frequente desce ao tamanho da outra
    rng = np.random.default_rng(SEED)
    idx_menor = train.index[train["underage"]].to_numpy()
    idx_maior = train.index[~train["underage"]].to_numpy()
    if len(idx_maior) >= len(idx_menor):
        idx = np.concatenate([idx_menor, rng.choice(idx_maior, size=len(idx_menor), replace=False)])
    else:
        idx = np.concatenate([rng.choice(idx_menor, size=len(idx_maior), replace=False), idx_maior])
    return train.loc[idx].reset_index(drop=True)


def bootstrap_agrupado(y: np.ndarray, p: np.ndarray, grupos: np.ndarray) -> tuple:
    rng = np.random.default_rng(SEED)
    unicos, inv = np.unique(grupos, return_inverse=True)
    linhas = [np.flatnonzero(inv == g) for g in range(len(unicos))]
    aucs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([linhas[g] for g in rng.integers(0, len(unicos), len(unicos))])
        if y[idx].min() == y[idx].max():
            continue  # reamostra com uma só classe: AUC indefinida
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5), len(aucs)


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]

    df = pd.read_csv("data/final/textage_pt_splits.csv", low_memory=False)
    lines = [
        "IC 95% da ROC-AUC (bootstrap agrupado por group_id na validação) — TF-IDF + Naive Bayes",
        f"ngram_range={ngram_range}, max_features={max_features}, seed={SEED}, {N_BOOT} reamostras",
        "",
        "fonte | modo | auc | ic_inf | ic_sup | grupos_val | grupos_menor_val | reamostras_validas",
    ]
    for fonte in FONTES:
        train = df[(df["source"] == fonte) & (df["split"] == "train")].reset_index(drop=True)
        val = df[(df["source"] == fonte) & (df["split"] == "val")].reset_index(drop=True)
        y = val["underage"].astype(int).to_numpy()
        grupos = val["group_id"].to_numpy()
        n_grupos_menor = val.loc[val["underage"], "group_id"].nunique()
        for modo, tr in [("natural", train), ("balanceado", balancear(train))]:
            vec, clf = treinar(tr, ngram_range, max_features)
            p = clf.predict_proba(vec.transform(val["text_model"].astype(str)))[:, 1]
            inf, sup, n_ok = bootstrap_agrupado(y, p, grupos)
            linha = (f"{fonte} | {modo} | {roc_auc_score(y, p):.4f} | {inf:.4f} | {sup:.4f} | "
                     f"{len(np.unique(grupos))} | {n_grupos_menor} | {n_ok}")
            print(linha)
            lines.append(linha)

    out = Path("outputs/results/tfidf_naive_bayes/ic_idade_na_fonte.txt")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()
