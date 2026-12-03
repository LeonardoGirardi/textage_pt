"""
scripts/artigo/testar_ordem_palavras_embaralhada.py

Teste de controle: embaralha a ORDEM das palavras dentro de cada entrada
(mantendo exatamente as mesmas palavras), e roda o baseline de novo.

Objetivo: separar duas hipóteses sobre de onde vem o sinal que o TF-IDF +
Naive Bayes usa pra "reconhecer" a fonte/classe:

  (a) Vem de QUAIS palavras aparecem (frequência/vocabulário) — nesse
      caso, embaralhar a ordem não deveria derrubar a acurácia quase nada,
      já que unigramas são invariantes à ordem por definição, e mesmo os
      bigramas embaralhados ainda combinam palavras do mesmo texto (não
      viram ruído puramente aleatório).
  (b) Vem de COMO as palavras se ordenam (estrutura sintática local,
      capturada pelos bigramas do ngram_range=(1,2)) — nesse caso, embaralhar
      deveria derrubar a acurácia de forma visível, já que a adjacência
      real das palavras é destruída.

Como os testes anteriores (scripts/artigo/testar_tfidf_vocab_compartilhado.py)
já mostraram que restringir o VOCABULÁRIO quase não muda a acurácia, a
expectativa é que embaralhar a ORDEM também não mude muito — reforçando
que o confundimento fonte/classe está na frequência relativa de palavras
comuns, não em estrutura sintática nem em vocabulário exclusivo.

Cuidado metodológico: o embaralhamento é determinístico (seed fixo por
linha, via índice), pra reprodutibilidade. Aplicado igualmente em treino
e validação, senão o vocabulário de bigramas do treino (já embaralhado)
não bateria com o padrão de bigramas da validação (não-embaralhada).

Usa só treino + VALIDAÇÃO (teste reservado pra avaliação final única).

Uso:
    python scripts/artigo/testar_ordem_palavras_embaralhada.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/controle_ordem_palavras_embaralhada.txt
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import TODAS_FONTES as FONTES  # noqa: E402  (lista única de fontes, v0.2.0)
SEED = 42


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def embaralhar_palavras(texts: pd.Series, seed: int = SEED) -> pd.Series:
    """Embaralha a ordem das palavras de cada texto, independentemente por
    linha, com seed determinístico (reprodutível) derivado do índice."""
    rng = np.random.default_rng(seed)
    out = []
    for text in texts.astype(str):
        palavras = text.split()
        idx = rng.permutation(len(palavras))
        out.append(" ".join(np.array(palavras)[idx]))
    return pd.Series(out, index=texts.index)


def avaliar_por_fonte(vectorizer, clf, val: pd.DataFrame, y_val, lines: list) -> float:
    X_val = vectorizer.transform(val["text_model_uso"].astype(str))
    pred = clf.predict(X_val)

    acc_geral = accuracy_score(y_val, pred)
    f1_geral = f1_score(y_val, pred, average="macro")
    lines.append(f"  Geral (todas as fontes) — Acurácia: {acc_geral:.4f}  |  F1 macro: {f1_geral:.4f}")

    val = val.copy()
    val["previsto"] = pred
    val["acertou"] = val["previsto"].values == y_val.values

    for fonte in FONTES:
        subset = val[val["source"] == fonte]
        if subset.empty:
            continue
        recall = subset["acertou"].mean()
        lines.append(f"    {fonte:22s}: recall {recall:.4f}  (n={len(subset):,})")

    return acc_geral


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    report_lines = [
        "Teste de controle: TF-IDF sobre texto com ordem das palavras embaralhada",
        f"ngram_range={ngram_range}, max_features={max_features}, seed={SEED}",
        "Objetivo: testar se o sinal vem de QUAIS palavras aparecem (frequência)",
        "ou de COMO elas se ordenam (bigramas/estrutura local).",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)
    baseline_majoritario = max(y_val.mean(), 1 - y_val.mean())
    report_lines.append(f"\nBaseline de classe majoritária (validação): {baseline_majoritario:.4f}")
    print(f"\n📊 Baseline de classe majoritária (validação): {baseline_majoritario:.4f}")

    print("\n=== ORIGINAL: ordem das palavras preservada ===")
    report_lines.append("\n=== ORIGINAL: ordem das palavras preservada ===")
    train["text_model_uso"] = train["text_model"]
    val["text_model_uso"] = val["text_model"]
    vec_original = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train_original = vec_original.fit_transform(train["text_model_uso"].astype(str))
    clf_original = MultinomialNB()
    clf_original.fit(X_train_original, y_train)
    acc_original = avaliar_por_fonte(vec_original, clf_original, val, y_val, report_lines)
    for line in report_lines[-(1 + len(FONTES)):]:
        print(line)

    print("\n🔀 Embaralhando a ordem das palavras (treino e validação)...")
    train["text_model_uso"] = embaralhar_palavras(train["text_model"])
    val["text_model_uso"] = embaralhar_palavras(val["text_model"])
    print(f"  Exemplo original : {train['text_model'].iloc[0]!r}")
    print(f"  Exemplo embaralhado: {train['text_model_uso'].iloc[0]!r}")

    print("\n=== EMBARALHADO: ordem das palavras destruída (mesmas palavras) ===")
    report_lines.append("\n=== EMBARALHADO: ordem das palavras destruída (mesmas palavras) ===")
    vec_embaralhado = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train_embaralhado = vec_embaralhado.fit_transform(train["text_model_uso"].astype(str))
    clf_embaralhado = MultinomialNB()
    clf_embaralhado.fit(X_train_embaralhado, y_train)
    acc_embaralhado = avaliar_por_fonte(vec_embaralhado, clf_embaralhado, val, y_val, report_lines)
    for line in report_lines[-(1 + len(FONTES)):]:
        print(line)

    print("\n=== INTERPRETAÇÃO ===")
    interpretacao = [
        "\n=== INTERPRETAÇÃO ===",
        f"Acurácia original (ordem preservada)  : {acc_original:.4f}",
        f"Acurácia com ordem embaralhada         : {acc_embaralhado:.4f}",
        f"Delta                                  : {acc_embaralhado - acc_original:+.4f}",
        f"Baseline classe majoritária             : {baseline_majoritario:.4f}",
        "",
    ]
    margem = 0.02
    if abs(acc_embaralhado - acc_original) <= margem:
        veredito = (
            "A acurácia praticamente não mudou. O sinal que o modelo usa vem de QUAIS "
            "palavras aparecem (frequência/vocabulário), não de como elas se ordenam. "
            "Isso é coerente com os testes anteriores (vocabulário restrito, "
            "leave-one-source-out): o confundimento fonte/classe está na distribuição "
            "de palavras de cada gênero textual, não em estrutura sintática — reforça "
            "que não existe um recorte de atributo textual (vocabulário exclusivo OU "
            "ordem/estrutura) que separe fonte de idade nesse dataset."
        )
    else:
        veredito = (
            "A acurácia caiu de forma visível ao embaralhar a ordem. Isso indica que "
            "parte do sinal capturado pelo baseline depende de estrutura local "
            "(bigramas/adjacência), não só da frequência de palavras isoladas — "
            "vale investigar quais bigramas mais contribuem para essa diferença."
        )
    interpretacao.append(veredito)
    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/controle_ordem_palavras_embaralhada.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
