"""
src/modeling/train_classifiers_features.py

Classificadores clássicos treinados nos ATRIBUTOS LINGUÍSTICOS
(src/features/extract_features.py — 39 colunas: estilo de superfície,
estrutura, POS/tempo verbal, legibilidade etc.), não em TF-IDF. Pedido do
orientador (22/09/2026, "pensar em outros modelos") depois da ablação
leave-one-source-out mostrar que o TF-IDF+Naive Bayes memoriza vocabulário
por fonte em vez de aprender idade (ver
outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out.txt).

Hipótese: atributos agregados (ex. comprimento médio de sentença,
type-token ratio, proporção de classes gramaticais) descrevem COMO a
pessoa escreve, não QUAIS palavras usa — é mais difícil memorizar
"vocabulário de fonte" através de uma métrica agregada do que através de
um vetor de frequência de palavra. Isso não é garantia de generalização
(um atributo pode variar por GÊNERO tanto quanto por IDADE — ver
docs/fundamentacao_atributos.md), mas é um teste diferente do TF-IDF.

Dois classificadores, pra responder "qual o melhor modelo pra essa
tarefa" com esse conjunto de atributos:
  - Regressão Logística (com StandardScaler — sensível à escala, e os
    atributos aqui variam de proporções 0-1 a contagens absolutas como
    n_chars): modelo linear, mais interpretável (coeficientes indicam
    direção/força de cada atributo).
  - Random Forest: não precisa de escala, captura interação não-linear
    entre atributos (ex. avg_sentence_length só importa combinado com
    type_token_ratio) — serve de teto de referência pra ver se a relação
    é mais complexa do que um modelo linear consegue capturar.

Uso:
    python src/modeling/train_classifiers_features.py

Lê: data/final/textage_pt_{train,val,test}.csv (gerados por
    src/modeling/split_data.py)
Gera: outputs/results/atributos_linguisticos/classificadores_relatorio.txt
"""

import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.extract_features import FEATURE_COLUMNS

RANDOM_SEED = 42


def avaliar(nome: str, clf, X, y, lines: list) -> float:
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
    return f1_macro


def top_coeficientes(clf_pipeline, feature_names, n=10) -> list:
    """Maiores coeficientes (em módulo) da Regressão Logística — direção
    positiva empurra pra 'menor', negativa empurra pra 'maior'."""
    logreg = clf_pipeline.named_steps["logisticregression"]
    coefs = pd.Series(logreg.coef_[0], index=feature_names).sort_values(key=abs, ascending=False)
    linhas = ["\nTop 10 atributos por peso (|coeficiente|) na Regressão Logística:",
              "(positivo => associado a 'menor'; negativo => associado a 'maior')"]
    for atributo, coef in coefs.head(n).items():
        linhas.append(f"  {atributo:26s}: {coef:+.4f}")
    return linhas


def importancia_features(clf, feature_names, n=10) -> list:
    """Maiores importâncias (redução de impureza) da Random Forest."""
    imp = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
    linhas = ["\nTop 10 atributos por importância na Random Forest:"]
    for atributo, valor in imp.head(n).items():
        linhas.append(f"  {atributo:26s}: {valor:.4f}")
    return linhas


def main():
    t0 = time.perf_counter()
    report_lines = [
        "Classificadores sobre atributos linguísticos (não TF-IDF)",
        f"Atributos ({len(FEATURE_COLUMNS)}): {', '.join(FEATURE_COLUMNS)}",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    test = pd.read_csv("data/final/textage_pt_test.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    report_lines.append(f"train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")

    X_train = train[FEATURE_COLUMNS]
    X_val = val[FEATURE_COLUMNS]
    X_test = test[FEATURE_COLUMNS]
    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)
    y_test = test["underage"].astype(int)

    print("\n🧠 Treinando Regressão Logística (com StandardScaler)...")
    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    )
    logreg.fit(X_train, y_train)

    report_lines.append("\n\n########## REGRESSÃO LOGÍSTICA ##########")
    f1_logreg_val = avaliar("LOGREG — VALIDAÇÃO", logreg, X_val, y_val, report_lines)
    f1_logreg_test = avaliar("LOGREG — TESTE", logreg, X_test, y_test, report_lines)
    coef_lines = top_coeficientes(logreg, FEATURE_COLUMNS)
    print("\n".join(coef_lines))
    report_lines.extend(coef_lines)

    print("\n🧠 Treinando Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=None, random_state=RANDOM_SEED, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    report_lines.append("\n\n########## RANDOM FOREST ##########")
    f1_rf_val = avaliar("RANDOM FOREST — VALIDAÇÃO", rf, X_val, y_val, report_lines)
    f1_rf_test = avaliar("RANDOM FOREST — TESTE", rf, X_test, y_test, report_lines)
    imp_lines = importancia_features(rf, FEATURE_COLUMNS)
    print("\n".join(imp_lines))
    report_lines.extend(imp_lines)

    melhor = "Regressão Logística" if f1_logreg_test >= f1_rf_test else "Random Forest"
    # F1 do baseline lido do relatório dele (o último "F1 (macro)" é o do teste), em vez de fixo no código
    ref = Path("outputs/results/tfidf_naive_bayes/baseline_relatorio.txt")
    f1_ref = [l.split(":")[1].strip() for l in ref.read_text().splitlines() if l.startswith("F1 (macro)")] if ref.exists() else []
    f1_ref = f1_ref[-1] if f1_ref else "(rode src/modeling/train_baseline.py)"
    resumo = [
        "\n\n=== RESUMO (F1 macro) ===",
        f"  Regressão Logística : val={f1_logreg_val:.4f}  test={f1_logreg_test:.4f}",
        f"  Random Forest       : val={f1_rf_val:.4f}  test={f1_rf_test:.4f}",
        f"\nMelhor no teste: {melhor}",
        "\nReferência (TF-IDF + Naive Bayes, outputs/results/tfidf_naive_bayes/baseline_relatorio.txt):",
        f"  F1 macro teste = {f1_ref} — comparar aqui é OUTRO experimento (features",
        "  agregadas vs. vocabulário completo), não uma disputa direta: o que",
        "  importa não é só qual acerta mais, é qual generaliza entre fontes",
        "  (ver leave-one-source-out equivalente, se for rodado nesse modelo).",
    ]
    print("\n".join(resumo))
    report_lines.extend(resumo)

    out_path = Path("outputs/results/atributos_linguisticos/classificadores_relatorio.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
