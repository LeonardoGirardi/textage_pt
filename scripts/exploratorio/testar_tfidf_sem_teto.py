"""
scripts/exploratorio/testar_tfidf_sem_teto.py

Teste pontual (não altera o pipeline principal): roda o mesmo baseline de
src/modeling/train_baseline.py, mas sem limite de vocabulário no TF-IDF
(max_features=None), pra comparar com o resultado obtido com o teto de
50.000 termos. Ideia: ver se o corte de vocabulário está custando alguma
coisa (ver docs/fundamentacao_atributos.md — o vocabulário bateu o teto
de 50k na rodada anterior).

Não mexe em configs/config.yaml nem em src/modeling/train_baseline.py —
é só pra essa comparação pontual.

Uso:
    python scripts/exploratorio/testar_tfidf_sem_teto.py

Lê: data/final/textage_pt_{train,val,test}.csv
Gera: outputs/results/tfidf_naive_bayes/comparacao_tfidf_teto.txt
"""

import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def treinar_e_avaliar(nome: str, max_features, X_train_text, X_val_text, X_test_text,
                       y_train, y_val, y_test, ngram_range: tuple, lines: list) -> None:
    t0 = time.perf_counter()

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)
    vocab_size = len(vectorizer.vocabulary_)

    clf = MultinomialNB()
    clf.fit(X_train, y_train)

    pred_val = clf.predict(X_val)
    pred_test = clf.predict(X_test)

    acc_val = accuracy_score(y_val, pred_val)
    f1_val = f1_score(y_val, pred_val, average="macro")
    acc_test = accuracy_score(y_test, pred_test)
    f1_test = f1_score(y_test, pred_test, average="macro")

    tempo = time.perf_counter() - t0

    bloco = [
        f"\n=== {nome} ===",
        f"max_features configurado : {max_features if max_features else 'sem teto'}",
        f"Vocabulário real          : {vocab_size:,} termos",
        f"Validação — Acurácia      : {acc_val:.4f}  |  F1 macro: {f1_val:.4f}",
        f"Teste      — Acurácia      : {acc_test:.4f}  |  F1 macro: {f1_test:.4f}",
        f"Tempo (vetorizar+treinar+avaliar): {tempo:.1f}s",
    ]
    print("\n".join(bloco))
    lines.extend(bloco)


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    teto_atual = cfg["max_features"]

    report_lines = [
        "Comparação: TF-IDF com teto de vocabulário vs. sem teto",
        f"ngram_range usado nos dois: {ngram_range}",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    test = pd.read_csv("data/final/textage_pt_test.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")

    X_train_text = train["text_model"].astype(str)
    X_val_text = val["text_model"].astype(str)
    X_test_text = test["text_model"].astype(str)
    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)
    y_test = test["underage"].astype(int)

    print(f"\n🔤 Rodada 1/2 — com teto atual ({teto_atual:,} termos)...")
    treinar_e_avaliar(
        f"COM TETO ({teto_atual:,} termos)", teto_atual,
        X_train_text, X_val_text, X_test_text, y_train, y_val, y_test,
        ngram_range, report_lines,
    )

    print("\n🔤 Rodada 2/2 — sem teto (max_features=None)...")
    treinar_e_avaliar(
        "SEM TETO", None,
        X_train_text, X_val_text, X_test_text, y_train, y_val, y_test,
        ngram_range, report_lines,
    )

    out_path = Path("outputs/results/tfidf_naive_bayes/comparacao_tfidf_teto.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
