"""
src/modeling/inspect_errors.py

Inspeciona os erros do baseline (mesmo TF-IDF + Naive Bayes de
src/modeling/train_baseline.py) na validação — para entender se os erros
se concentram numa fonte específica (evidência de que o modelo aprende
gênero/fonte, não idade) ou estão espalhados (mais consistente com sinal
de idade real). Complementa a ressalva já registrada sobre o resultado
forte do baseline (ver TCC_memoria.md).

Retreina o mesmo modelo (rápido, ~8s) em vez de carregar um salvo, pra não
precisar mexer em train_baseline.py.

Uso:
    python src/modeling/inspect_errors.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/erros_baseline_validacao.csv (todos os erros da
      validação, com texto, fonte, idade, classe prevista e confiança)
"""

import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    X_train_text = train["text_model"].astype(str)
    X_val_text = val["text_model"].astype(str)
    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)

    ngram_range = tuple(cfg["ngram_range"])
    print(f"\n🔤 Vetorizando e treinando (mesmo setup do baseline)...")
    vectorizer = TfidfVectorizer(max_features=cfg["max_features"], ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)

    clf = MultinomialNB()
    clf.fit(X_train, y_train)

    pred = clf.predict(X_val)
    proba = clf.predict_proba(X_val)  # colunas [P(maior=0), P(menor=1)]
    confianca = proba.max(axis=1)

    val = val.copy()
    val["previsto"] = pred
    val["confianca"] = confianca
    val["acertou"] = val["previsto"].values == y_val.values

    erros = val[~val["acertou"]].copy()
    acertos = val[val["acertou"]]
    print(f"\n📊 Total de erros na validação: {len(erros):,} / {len(val):,} ({len(erros) / len(val) * 100:.2f}%)")

    # Falsos negativos: real menor (True), previsto maior (0)
    fn = erros[(erros["underage"]) & (erros["previsto"] == 0)]
    # Falsos positivos: real maior (False), previsto menor (1)
    fp = erros[(~erros["underage"]) & (erros["previsto"] == 1)]

    print(f"\n❌ Falsos negativos (real=menor, previsto=maior): {len(fn):,}")
    print("   Por fonte:")
    for src, n in fn["source"].value_counts().items():
        pct_da_fonte = n / (val["source"] == src).sum() * 100
        print(f"     {src:22s}: {n:>5,}  ({pct_da_fonte:.2f}% de todas as entradas dessa fonte na validação)")

    print(f"\n❌ Falsos positivos (real=maior, previsto=menor): {len(fp):,}")
    print("   Por fonte:")
    for src, n in fp["source"].value_counts().items():
        pct_da_fonte = n / (val["source"] == src).sum() * 100
        print(f"     {src:22s}: {n:>5,}  ({pct_da_fonte:.2f}% de todas as entradas dessa fonte na validação)")

    print(f"\n🎯 Confiança média do modelo nos ERROS  : {erros['confianca'].mean():.3f}")
    print(f"🎯 Confiança média do modelo nos ACERTOS: {acertos['confianca'].mean():.3f}")
    print("   (confiança = probabilidade que o Naive Bayes deu pra classe que ele escolheu)")

    amostra_cols = ["text", "source", "age", "underage", "previsto", "confianca"]
    amostra_cols = [c for c in amostra_cols if c in erros.columns]
    n_amostra = min(30, len(erros))
    amostra = erros.sample(n_amostra, random_state=42)

    print(f"\n📝 Amostra de {n_amostra} erros (aleatória, seed=42) pra leitura manual:")
    for _, row in amostra.iterrows():
        texto_curto = str(row["text"])[:150].replace("\n", " ")
        real = "menor" if row["underage"] else "maior"
        prev = "menor" if row["previsto"] == 1 else "maior"
        print(f"  [{row['source']:20s}] real={real:5s} previsto={prev:5s} conf={row['confianca']:.2f} | {texto_curto}")

    out_cols = ["text", "text_model", "source", "age", "underage", "previsto", "confianca"]
    out_cols = [c for c in out_cols if c in erros.columns]
    out_path = Path("outputs/results/tfidf_naive_bayes/erros_baseline_validacao.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    erros[out_cols].to_csv(out_path, index=False)
    print(f"\n💾 {out_path} ({len(erros):,} linhas — todos os erros, não só a amostra)")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
