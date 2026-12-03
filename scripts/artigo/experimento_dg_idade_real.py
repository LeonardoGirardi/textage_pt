"""
scripts/artigo/experimento_dg_idade_real.py

Mesmo teste de scripts/artigo/experimento_b2w_idade_real.py, agora com Discurso &
Gramática: segundo (e último) ponto do dataset onde idade REAL varia nas
duas classes DENTRO do mesmo gênero textual (fala+escrita do mesmo
informante — ver src/collection/collect_dg.py). Qualquer sinal encontrado
aqui também não pode vir do confundimento fonte/gênero exposto nos outros
testes.

Diferença importante em relação ao B2W: lá a amostra era extremamente
desbalanceada (~360 menores contra ~120 mil maiores, 0,3%). Aqui já é bem
mais equilibrado por natureza (~39% maior / 61% menor), o que permitiu
verificar, em 22/09/2026, se o teste se sustenta com um conjunto mais
equilibrado.
Mesmo assim, mantém os dois experimentos (natural + balanceado) pra
comparar direto com o resultado do B2W.

Dois experimentos (TF-IDF + Naive Bayes, mesmo setup do baseline):
  1. Distribuição natural (~39/61) — avaliado por ROC-AUC.
  2. Treino balanceado (undersampling da classe maior no treino, seed
     fixo) — testa se, numa disputa justa, o modelo aprende algo que
     generalize pra validação real.

Usa só treino + validação (teste reservado pra avaliação final única).

Uso:
    python scripts/artigo/experimento_dg_idade_real.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/experimento_dg_idade_real.txt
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
FONTE = "Discurso & Gramática"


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
    lines.append(f"  Acurácia            : {acc:.4f}  (referência: sempre 'menor' = {y_val.mean():.4f})")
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
        "Experimento Discurso & Gramática-only: sinal de idade real dentro do MESMO gênero textual",
        f"ngram_range={ngram_range}, max_features={max_features}, seed={SEED}",
        "Segundo ponto do projeto (depois do B2W) onde idade e gênero textual variam de",
        "forma independente — aqui já naturalmente mais equilibrado (~39/61) que o B2W (~0,3/99,7).",
    ]

    print("📂 Carregando splits (filtrando só Discurso & Gramática)...")
    train_full = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val_full = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    train = train_full[train_full["source"] == FONTE].reset_index(drop=True)
    val = val_full[val_full["source"] == FONTE].reset_index(drop=True)

    n_menor_train = int(train["underage"].sum())
    n_menor_val = int(val["underage"].sum())
    msg = (
        f"  DG no treino: {len(train):,} ({n_menor_train} menores, "
        f"{n_menor_train/len(train)*100:.1f}%)\n"
        f"  DG na validação: {len(val):,} ({n_menor_val} menores, "
        f"{n_menor_val/len(val)*100:.1f}%)"
    )
    print(msg)
    report_lines.append(f"\n{msg}")

    y_train = train["underage"].astype(int)
    y_val = val["underage"].astype(int)
    X_train_text = train["text_model"]
    X_val_text = val["text_model"]

    # --- Experimento 1: distribuição natural (já razoavelmente equilibrada) ---
    print("\n=== EXPERIMENTO 1: distribuição natural (~39/61) ===")
    report_lines.append("\n=== EXPERIMENTO 1: distribuição natural (~39/61) ===")
    vec1 = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train1 = vec1.fit_transform(X_train_text.astype(str))
    clf1 = MultinomialNB()
    clf1.fit(X_train1, y_train)
    res1 = avaliar("Treino com todos os dados (natural)", clf1, vec1, X_val_text, y_val, report_lines)

    # --- Experimento 2: amostra balanceada no treino ---
    print("\n=== EXPERIMENTO 2: treino balanceado (undersampling da classe maior) ===")
    report_lines.append("\n=== EXPERIMENTO 2: treino balanceado (undersampling da classe maior) ===")
    rng = np.random.default_rng(SEED)
    idx_menor = train.index[train["underage"]].to_numpy()
    idx_maior = train.index[~train["underage"]].to_numpy()
    idx_menor_amostra = rng.choice(idx_menor, size=len(idx_maior), replace=False)
    idx_balanceado = np.concatenate([idx_menor_amostra, idx_maior])
    train_bal = train.loc[idx_balanceado].reset_index(drop=True)
    y_train_bal = train_bal["underage"].astype(int)

    print(f"  Treino balanceado: {len(train_bal):,} linhas ({len(idx_maior)} de cada classe)")
    report_lines.append(f"  Treino balanceado: {len(train_bal):,} linhas ({len(idx_maior)} de cada classe)")

    vec2 = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train2 = vec2.fit_transform(train_bal["text_model"].astype(str))
    clf2 = MultinomialNB()
    clf2.fit(X_train2, y_train_bal)
    res2 = avaliar(
        "Treino balanceado, avaliado na validação real",
        clf2, vec2, X_val_text, y_val, report_lines,
    )

    print("\n=== INTERPRETAÇÃO ===")
    interpretacao = ["\n=== INTERPRETAÇÃO ==="]
    if res1["auc"] > 0.65 or res2["auc"] > 0.65:
        interpretacao.append(
            f"ROC-AUC ficou acima de 0,65 (natural: {res1['auc']:.4f}, balanceado: "
            f"{res2['auc']:.4f}) — evidência de sinal de idade real dentro do mesmo gênero "
            f"textual, num segundo ponto independente do projeto (além do B2W). Amostra "
            f"ainda pequena (n={len(train):,} no treino, n={len(val):,} na validação), mas "
            "duas fontes concordando reforça a conclusão."
        )
    elif res1["auc"] > 0.55 or res2["auc"] > 0.55:
        interpretacao.append(
            f"ROC-AUC ficou modestamente acima de 0,5 (natural: {res1['auc']:.4f}, "
            f"balanceado: {res2['auc']:.4f}) — sinal fraco, mas não nulo. Compatível com o "
            "resultado do B2W (ver outputs/results/tfidf_naive_bayes/experimento_b2w_idade_real.txt): "
            "existe alguma diferença de idade capturável no texto, mas pequena."
        )
    else:
        interpretacao.append(
            f"ROC-AUC ficou perto de 0,5 nos dois experimentos (natural: {res1['auc']:.4f}, "
            f"balanceado: {res2['auc']:.4f}) — sem evidência de sinal de idade discriminável "
            "dentro do mesmo gênero textual, com esse volume de dados. Compatível com o "
            "achado central do projeto: sem confundimento de fonte, o sinal desaparece."
        )
    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/experimento_dg_idade_real.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
