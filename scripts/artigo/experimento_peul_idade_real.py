"""
scripts/artigo/experimento_peul_idade_real.py

Mesmo teste de scripts/artigo/experimento_dg_idade_real.py, agora com o PEUL/Censo
1980: terceiro ponto do dataset onde a idade REAL varia nas duas classes
DENTRO do mesmo gênero textual (entrevista sociolinguística, mesmo roteiro
para crianças, adolescentes e adultos — ver
src/collection/collect_peul_censo1980.py). Qualquer sinal encontrado aqui
não pode vir do confundimento fonte/gênero.

Diferença em relação ao D&G: o PEUL tem poucos falantes (o split agrupa por
falante, e a validação tem só 6, sendo 2 menores). Por isso, além do
protocolo treino → validação (comparável ao B2W e ao D&G), roda uma
validação cruzada agrupada por falante (GroupKFold, 5 dobras) sobre
treino + validação, que usa todos os falantes como avaliação uma vez.

Dois experimentos (TF-IDF + Naive Bayes, mesmo setup do baseline):
  1. Distribuição natural (~52/48).
  2. Treino balanceado (undersampling da classe majoritária no treino).

Usa só treino + validação (teste reservado pra avaliação final única).

Uso:
    python scripts/artigo/experimento_peul_idade_real.py

Lê: data/final/textage_pt_splits.csv (precisa do group_id)
Gera: outputs/results/tfidf_naive_bayes/experimento_peul_idade_real.txt
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB

SEED = 42
FONTE = "PEUL-1980"
N_DOBRAS = 5


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def balancear(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Undersampling da classe majoritária até o tamanho da minoritária."""
    idx_menor = df.index[df["underage"]].to_numpy()
    idx_maior = df.index[~df["underage"]].to_numpy()
    n = min(len(idx_menor), len(idx_maior))
    idx = np.concatenate([rng.choice(idx_menor, n, replace=False), rng.choice(idx_maior, n, replace=False)])
    return df.loc[idx]


def treinar_avaliar(train: pd.DataFrame, val: pd.DataFrame, ngram_range, max_features) -> dict:
    vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = vec.fit_transform(train["text_model"].astype(str))
    clf = MultinomialNB().fit(X_train, train["underage"].astype(int))
    X_val = vec.transform(val["text_model"].astype(str))
    y_val = val["underage"].astype(int)
    pred = clf.predict(X_val)
    proba_menor = clf.predict_proba(X_val)[:, 1]
    return {
        "acc": accuracy_score(y_val, pred),
        "f1_macro": f1_score(y_val, pred, average="macro"),
        "recall_menor": recall_score(y_val, pred, pos_label=1, zero_division=0),
        "recall_maior": recall_score(y_val, pred, pos_label=0, zero_division=0),
        "auc": roc_auc_score(y_val, proba_menor),
        "ref": max(y_val.mean(), 1 - y_val.mean()),
        "n_menor": int(y_val.sum()),
        "n_maior": int((1 - y_val).sum()),
    }


def formatar(nome: str, r: dict) -> list:
    return [
        f"\n--- {nome} ---",
        f"  Acurácia            : {r['acc']:.4f}  (referência: classe majoritária = {r['ref']:.4f})",
        f"  F1 macro            : {r['f1_macro']:.4f}",
        f"  Recall menor (n={r['n_menor']})   : {r['recall_menor']:.4f}",
        f"  Recall maior (n={r['n_maior']}) : {r['recall_maior']:.4f}",
        f"  ROC-AUC             : {r['auc']:.4f}  (0.5 = chute aleatório, 1.0 = separação perfeita)",
    ]


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    lines = [
        "Experimento PEUL-1980-only: sinal de idade real dentro do MESMO gênero textual",
        f"ngram_range={ngram_range}, max_features={max_features}, seed={SEED}",
        "Terceiro ponto do projeto (depois do B2W e do D&G) onde idade e gênero textual",
        "variam de forma independente: entrevista sociolinguística com o mesmo roteiro.",
    ]

    print("📂 Carregando splits (filtrando só PEUL-1980)...")
    df = pd.read_csv("data/final/textage_pt_splits.csv", low_memory=False)
    df = df[(df["source"] == FONTE) & df["split"].isin(["train", "val"])].reset_index(drop=True)
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    for nome, parte in [("treino", train), ("validação", val)]:
        falantes = parte.groupby("underage")["group_id"].nunique()
        msg = (
            f"  PEUL no {nome}: {len(parte):,} linhas ({int(parte['underage'].sum())} de menores, "
            f"{parte['underage'].mean()*100:.1f}%), falantes: {falantes.get(True, 0)} menores, "
            f"{falantes.get(False, 0)} maiores"
        )
        lines.append(msg)

    # --- Protocolo 1: treino → validação (comparável ao B2W e ao D&G) ---
    lines.append("\n=== PROTOCOLO 1: treino → validação (mesmo do B2W e do D&G) ===")
    rng = np.random.default_rng(SEED)
    res_nat = treinar_avaliar(train, val, ngram_range, max_features)
    res_bal = treinar_avaliar(balancear(train, rng), val, ngram_range, max_features)
    lines += formatar("Distribuição natural", res_nat)
    lines += formatar("Treino balanceado", res_bal)

    # --- Protocolo 2: GroupKFold por falante sobre treino + validação ---
    lines.append(f"\n=== PROTOCOLO 2: validação cruzada por falante ({N_DOBRAS} dobras, treino + validação) ===")
    lines.append("  Cada falante aparece em uma única dobra de avaliação; nenhum falante fica nos dois lados.")
    gkf = GroupKFold(n_splits=N_DOBRAS)
    linhas_cv = []
    for dobra, (i_tr, i_te) in enumerate(gkf.split(df, df["underage"], groups=df["group_id"]), start=1):
        tr, te = df.iloc[i_tr], df.iloc[i_te]
        if te["underage"].nunique() < 2:
            lines.append(f"  dobra {dobra}: só uma classe na avaliação, ignorada")
            continue
        for modo, tr_modo in [("natural", tr), ("balanceado", balancear(tr, rng))]:
            r = treinar_avaliar(tr_modo, te, ngram_range, max_features)
            r.update(dobra=dobra, modo=modo, falantes_avaliados=te["group_id"].nunique())
            linhas_cv.append(r)
    cv = pd.DataFrame(linhas_cv)
    for modo in ["natural", "balanceado"]:
        sub = cv[cv["modo"] == modo]
        aucs = ", ".join(f"{a:.3f}" for a in sub["auc"])
        lines.append(
            f"  {modo:<10}: ROC-AUC médio {sub['auc'].mean():.4f} (dp {sub['auc'].std():.4f}; dobras: {aucs}) | "
            f"F1 macro médio {sub['f1_macro'].mean():.4f}"
        )

    auc_cv = cv[cv["modo"] == "balanceado"]["auc"].mean()
    lines.append("\n=== INTERPRETAÇÃO ===")
    if auc_cv > 0.65:
        lines.append(
            f"ROC-AUC médio por falante acima de 0,65 ({auc_cv:.4f}): sinal de idade real dentro do "
            "mesmo gênero textual, em linha com o B2W e o D&G."
        )
    elif auc_cv > 0.55:
        lines.append(
            f"ROC-AUC médio por falante modestamente acima de 0,5 ({auc_cv:.4f}): sinal fraco, mas não nulo."
        )
    else:
        lines.append(
            f"ROC-AUC médio por falante perto de 0,5 ({auc_cv:.4f}): sem evidência de sinal de idade "
            "discriminável dentro do PEUL com esse volume de falantes."
        )

    print("\n".join(lines))
    out_path = Path("outputs/results/tfidf_naive_bayes/experimento_peul_idade_real.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")
    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
