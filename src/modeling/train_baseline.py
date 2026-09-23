"""
src/modeling/train_baseline.py

Baseline clássico: TF-IDF sobre "text_model" (só tokens — sem pontuação,
emoji ou marcadores de risada, conforme pedido do orientador de trabalhar
exclusivamente com tokens) + Naive Bayes multinomial, para a classificação
binária menor/maior de idade.

Config em configs/config.yaml (modeling.baseline): max_features=50000,
ngram_range=[1,2] (unigramas e bigramas).

Uso:
    python src/modeling/train_baseline.py

Lê: data/final/textage_pt_{train,val,test}.csv (gerados por
    src/modeling/split_data.py, já com o filtro de tokens min=3/max=100)
Gera: outputs/results/tfidf_naive_bayes/baseline_relatorio.txt
"""

import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def avaliar(nome: str, clf, X, y, lines: list) -> None:
    pred = clf.predict(X)
    acc = accuracy_score(y, pred)
    f1_macro = f1_score(y, pred, average="macro")
    f1_menor = f1_score(y, pred, pos_label=1)
    report = classification_report(y, pred, target_names=["maior (0)", "menor (1)"])
    cm = confusion_matrix(y, pred)

    bloco = [
        f"\n=== {nome} ===",
        f"Acurácia      : {acc:.4f}",
        f"F1 (macro)    : {f1_macro:.4f}",
        f"F1 (menor=1)  : {f1_menor:.4f}",
        "",
        report,
        "Matriz de confusão (linhas=real, colunas=previsto; ordem [maior, menor]):",
        str(cm),
    ]
    print("\n".join(bloco))
    lines.extend(bloco)


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    report_lines = []

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    test = pd.read_csv("data/final/textage_pt_test.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    report_lines.append(
        f"Baseline TF-IDF + Naive Bayes (só tokens — text_model)\n"
        f"train: {len(train):,} | val: {len(val):,} | test: {len(test):,}"
    )

    X_train_text = train["text_model"].astype(str)
    X_val_text = val["text_model"].astype(str)
    X_test_text = test["text_model"].astype(str)
    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)
    y_test = test["underage"].astype(int)

    ngram_range = tuple(cfg["ngram_range"])
    print(f"\n🔤 Vetorizando (TF-IDF, max_features={cfg['max_features']:,}, ngram_range={ngram_range})...")
    vectorizer = TfidfVectorizer(max_features=cfg["max_features"], ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)
    print(f"  Vocabulário: {len(vectorizer.vocabulary_):,} termos")

    print("\n🧠 Treinando Naive Bayes multinomial...")
    clf = MultinomialNB()
    clf.fit(X_train, y_train)

    avaliar("VALIDAÇÃO", clf, X_val, y_val, report_lines)
    avaliar("TESTE", clf, X_test, y_test, report_lines)

    out_path = Path("outputs/results/tfidf_naive_bayes/baseline_relatorio.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
