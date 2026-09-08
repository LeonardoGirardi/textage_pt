"""
scripts/ablacao_leave_one_source_out.py

Teste de ablação "leave-one-source-out": pra cada fonte MENOR (CHILDES-PT,
Essay-BR, Redações do 5º ano), treina o baseline (TF-IDF + Naive Bayes,
mesmo setup de src/modeling/train_baseline.py) SEM NENHUMA linha dessa
fonte no treino, e depois mede se o modelo ainda reconhece essa fonte
como "menor" na validação — que ele nunca viu durante o treino, nem em
vocabulário nem em padrão de escrita.

Lógica: se o modelo aprendeu um sinal de IDADE que generaliza entre
fontes, a recall na fonte excluída deve continuar razoável. Se ele
aprendeu só o GÊNERO/ESTILO de cada fonte (hipótese que a inspeção de
erros já sugeria — ver outputs/results/erros_baseline_validacao.csv),
a recall na fonte excluída deve desabar, já que o modelo nunca viu esse
estilo rotulado como "menor".

B2W-Reviews (única fonte "maior") nunca é excluída — sem ela não sobra
nenhum exemplo de "maior" pra treinar o classificador binário.

Usa só a VALIDAÇÃO pra medir (não o teste, que fica reservado pra
avaliação final única — ver metodologia do split).

Uso:
    python scripts/ablacao_leave_one_source_out.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/ablacao_leave_one_source_out.txt
"""

import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

FONTES_MENOR = ["CHILDES-PT", "Essay-BR", "Redações do 5º ano"]
FONTE_MAIOR = "B2W-Reviews"


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def treinar(train_subset: pd.DataFrame, ngram_range: tuple, max_features):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(train_subset["text_model"].astype(str))
    y_train = train_subset["underage"].astype(int)
    clf = MultinomialNB()
    clf.fit(X_train, y_train)
    return vectorizer, clf


def avaliar_por_fonte(vectorizer, clf, val: pd.DataFrame, lines: list, fonte_excluida: str = None):
    X_val = vectorizer.transform(val["text_model"].astype(str))
    y_val = val["underage"].astype(int)
    pred = clf.predict(X_val)

    acc_geral = accuracy_score(y_val, pred)
    f1_geral = f1_score(y_val, pred, average="macro")
    lines.append(f"  Geral (todas as fontes) — Acurácia: {acc_geral:.4f}  |  F1 macro: {f1_geral:.4f}")

    val = val.copy()
    val["previsto"] = pred
    val["acertou"] = val["previsto"].values == y_val.values

    for fonte in FONTES_MENOR + [FONTE_MAIOR]:
        subset = val[val["source"] == fonte]
        if subset.empty:
            continue
        recall = subset["acertou"].mean()
        marca = "  <-- EXCLUÍDA DO TREINO" if fonte == fonte_excluida else ""
        lines.append(f"    {fonte:22s}: recall {recall:.4f}  (n={len(subset):,}){marca}")


def main():
    t0 = time.perf_counter()
    config = load_config()
    cfg = config["modeling"]["baseline"]
    ngram_range = tuple(cfg["ngram_range"])
    max_features = cfg["max_features"]

    report_lines = [
        "Ablação leave-one-source-out — baseline TF-IDF + Naive Bayes",
        f"ngram_range={ngram_range}, max_features={max_features}",
        "Recall = % de linhas dessa fonte que o modelo classificou corretamente",
        "(como cada fonte tem uma classe fixa, recall aqui = acurácia por fonte).",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    print("\n=== CONTROLE: todas as fontes no treino ===")
    report_lines.append("\n=== CONTROLE: todas as fontes no treino ===")
    vec, clf = treinar(train, ngram_range, max_features)
    avaliar_por_fonte(vec, clf, val, report_lines)
    for line in report_lines[-6:]:
        print(line)

    for fonte in FONTES_MENOR:
        titulo = f"\n=== SEM '{fonte}' NO TREINO ==="
        print(titulo)
        report_lines.append(titulo)

        train_subset = train[train["source"] != fonte]
        print(f"  treino sem '{fonte}': {len(train_subset):,} linhas (era {len(train):,})")
        report_lines.append(f"  treino sem '{fonte}': {len(train_subset):,} linhas (era {len(train):,})")

        vec, clf = treinar(train_subset, ngram_range, max_features)
        avaliar_por_fonte(vec, clf, val, report_lines, fonte_excluida=fonte)
        for line in report_lines[-7:]:
            print(line)

    out_path = Path("outputs/results/ablacao_leave_one_source_out.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
