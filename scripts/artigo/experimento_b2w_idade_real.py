"""
scripts/artigo/experimento_b2w_idade_real.py

Primeiro teste do projeto SEM o confundimento fonte/classe: usa só
B2W-Reviews, a única fonte com idade individual real tanto pra menores
quanto pra maiores (ver src/collection/collect_b2w.py — correção de
18/09/2026: 360 avaliadores reais com <18 anos, antes descartados por um
filtro que assumia a fonte inteira como "maior"). Dentro do B2W o GÊNERO
TEXTUAL é constante (review de produto) — então qualquer sinal encontrado
aqui não pode vir do confundimento que os testes anteriores expuseram
(vocabulário restrito, leave-one-source-out, ordem embaralhada).

Amostra pequena e MUITO desbalanceada (~360 menores contra ~120 mil
maiores) — não dá pra tirar uma conclusão definitiva de TCC inteiro
daqui, é um teste piloto. Mas é o único ponto do projeto onde idade e
gênero textual variam de forma independente, então vale rodar.

Dois experimentos:
  1. Classificador natural (TF-IDF + NB, mesmo setup do baseline) sobre a
     distribuição real desbalanceada — avaliado por ROC-AUC (não por
     acurácia: sempre prever "maior" já dá ~99,7% de acurácia aqui, então
     acurácia sozinha seria enganosa). ROC-AUC = 0,5 é equivalente a
     chute aleatório; > 0,5 indica algum poder discriminativo real.
  2. Classificador treinado em amostra BALANCEADA (undersampling do
     "maior" pro mesmo tamanho do "menor" no treino, seed fixo) — testa
     se, numa disputa justa (mesma quantidade de exemplo por classe), o
     modelo consegue aprender algo que generalize pra validação real
     (ainda desbalanceada).

Usa só treino + validação (teste reservado pra avaliação final única).

Uso:
    python scripts/artigo/experimento_b2w_idade_real.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/experimento_b2w_idade_real.txt
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

SEED = 42


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def avaliar(nome: str, clf, vectorizer, val_text, y_val, lines: list) -> dict:
    X_val = vectorizer.transform(val_text.astype(str))
    pred = clf.predict(X_val)
    proba_menor = clf.predict_proba(X_val)[:, 1]  # coluna da classe underage=1

    acc = accuracy_score(y_val, pred)
    f1_macro = f1_score(y_val, pred, average="macro")
    recall_menor = recall_score(y_val, pred, pos_label=1, zero_division=0)
    recall_maior = recall_score(y_val, pred, pos_label=0, zero_division=0)
    try:
        auc = roc_auc_score(y_val, proba_menor)
    except ValueError:
        auc = float("nan")  # só uma classe presente na validação

    lines.append(f"\n--- {nome} ---")
    lines.append(f"  Acurácia            : {acc:.4f}  (referência: sempre 'maior' = {1 - y_val.mean():.4f})")
    lines.append(f"  F1 macro            : {f1_macro:.4f}")
    lines.append(f"  Recall menor (n={int(y_val.sum())})   : {recall_menor:.4f}")
    lines.append(f"  Recall maior (n={int((1 - y_val).sum())}) : {recall_maior:.4f}")
    lines.append(f"  ROC-AUC             : {auc:.4f}  (0.5 = chute aleatório, 1.0 = separação perfeita)")
    for line in lines[-6:]:
        print(line)

    return {"acc": acc, "f1_macro": f1_macro, "recall_menor": recall_menor, "recall_maior": recall_maior, "auc": auc}


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    report_lines = [
        "Experimento B2W-Reviews-only: sinal de idade real dentro do MESMO gênero textual",
        f"ngram_range={ngram_range}, max_features={max_features}, seed={SEED}",
        "Único ponto do projeto onde idade e gênero textual variam de forma independente",
        "(ver src/collection/collect_b2w.py — correção de 18/09/2026).",
    ]

    print("📂 Carregando splits (filtrando só B2W-Reviews)...")
    train_full = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val_full = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    train = train_full[train_full["source"] == "B2W-Reviews"].reset_index(drop=True)
    val = val_full[val_full["source"] == "B2W-Reviews"].reset_index(drop=True)

    n_menor_train = int(train["underage"].sum())
    n_menor_val = int(val["underage"].sum())
    msg = (
        f"  B2W no treino: {len(train):,} ({n_menor_train} menores, "
        f"{n_menor_train/len(train)*100:.2f}%)\n"
        f"  B2W na validação: {len(val):,} ({n_menor_val} menores, "
        f"{n_menor_val/len(val)*100:.2f}%)"
    )
    print(msg)
    report_lines.append(f"\n{msg}")

    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)
    X_train_text = train["text_model"]
    X_val_text = val["text_model"]

    # --- Experimento 1: distribuição natural (muito desbalanceada) ---
    print("\n=== EXPERIMENTO 1: distribuição natural (desbalanceada) ===")
    report_lines.append("\n=== EXPERIMENTO 1: distribuição natural (desbalanceada) ===")
    vec1 = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train1 = vec1.fit_transform(X_train_text.astype(str))
    clf1 = MultinomialNB()
    clf1.fit(X_train1, y_train)
    res1 = avaliar("Treino com todos os dados (desbalanceado)", clf1, vec1, X_val_text, y_val, report_lines)

    # --- Experimento 2: amostra balanceada no treino ---
    print("\n=== EXPERIMENTO 2: treino balanceado (undersampling do 'maior') ===")
    report_lines.append("\n=== EXPERIMENTO 2: treino balanceado (undersampling do 'maior') ===")
    rng = np.random.default_rng(SEED)
    idx_menor = train.index[train["underage"]].to_numpy()
    idx_maior = train.index[~train["underage"]].to_numpy()
    idx_maior_amostra = rng.choice(idx_maior, size=len(idx_menor), replace=False)
    idx_balanceado = np.concatenate([idx_menor, idx_maior_amostra])
    train_bal = train.loc[idx_balanceado].reset_index(drop=True)
    y_train_bal = train_bal["underage"].astype(int)

    print(f"  Treino balanceado: {len(train_bal):,} linhas ({len(idx_menor)} de cada classe)")
    report_lines.append(f"  Treino balanceado: {len(train_bal):,} linhas ({len(idx_menor)} de cada classe)")

    vec2 = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train2 = vec2.fit_transform(train_bal["text_model"].astype(str))
    clf2 = MultinomialNB()
    clf2.fit(X_train2, y_train_bal)
    res2 = avaliar(
        "Treino balanceado, avaliado na validação real (desbalanceada)",
        clf2, vec2, X_val_text, y_val, report_lines,
    )

    print("\n=== INTERPRETAÇÃO ===")
    interpretacao = ["\n=== INTERPRETAÇÃO ==="]
    if res1["auc"] > 0.65 or res2["auc"] > 0.65:
        interpretacao.append(
            f"ROC-AUC ficou acima de 0,65 (desbalanceado: {res1['auc']:.4f}, balanceado: "
            f"{res2['auc']:.4f}) — isso é evidência de sinal de idade real, capturado sem "
            "nenhum confundimento de fonte/gênero textual (é a primeira vez no projeto que "
            "esse tipo de sinal aparece de forma isolada). A amostra de menores é pequena "
            f"(n={n_menor_train} no treino, n={n_menor_val} na validação), então o resultado "
            "é um indício, não uma prova definitiva — merece um teste dedicado, talvez com "
            "mais dados de menores de fontes parecidas (reviews/comentários de produto)."
        )
    elif res1["auc"] > 0.55 or res2["auc"] > 0.55:
        interpretacao.append(
            f"ROC-AUC ficou modestamente acima de 0,5 (desbalanceado: {res1['auc']:.4f}, "
            f"balanceado: {res2['auc']:.4f}) — sinal fraco, mas não nulo. Compatível com "
            "'existe alguma diferença de idade capturável no texto, mas pequena' — nada "
            "perto da separação quase perfeita (~97%) que o baseline confundido mostrava "
            "entre fontes. A amostra pequena de menores limita a confiança nesse número."
        )
    else:
        interpretacao.append(
            f"ROC-AUC ficou perto de 0,5 nos dois experimentos (desbalanceado: "
            f"{res1['auc']:.4f}, balanceado: {res2['auc']:.4f}) — não há evidência de sinal "
            "de idade discriminável dentro do mesmo gênero textual, pelo menos com esse "
            "volume de dados de menores. Isso é consistente com a hipótese de que boa parte "
            "do que o baseline confundido capturava era mesmo só gênero textual, não idade."
        )
    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/experimento_b2w_idade_real.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
