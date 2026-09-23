"""
scripts/ablacao_leave_one_source_out_atributos.py

Mesmo teste de scripts/ablacao_leave_one_source_out.py (leave-one-source-out:
treina sem uma fonte, mede se o modelo ainda reconhece essa fonte na
validação), só que aqui o classificador é o Random Forest sobre ATRIBUTOS
LINGUÍSTICOS (src/modeling/train_classifiers_features.py), não TF-IDF+NB.

AINDA NÃO FOI RODADO — escrito em 22/09/2026 pra não perder o plano do
teste (pedido do Leo), fica pronto pra rodar quando quiser.

Por que vale a pena, mesmo o Random Forest tendo F1 macro menor que o
TF-IDF+NB no teste comum (0.8605 vs 0.8883 — ver
outputs/results/atributos_linguisticos/classificadores_relatorio.txt):
acurácia bruta não é a pergunta certa aqui. A pergunta é se um modelo
treinado em atributos AGREGADOS (comprimento de sentença, POS ratios,
legibilidade etc., 39 colunas) generaliza melhor entre fontes do que um
modelo de frequência de palavra — já que agregados são, em teoria, mais
difíceis de "decorar por fonte" do que vocabulário bruto. Se a recall da
fonte excluída também desabar aqui do mesmo jeito que no TF-IDF+NB, é
evidência de que o confundimento classe/fonte não é um artefato só do
TF-IDF — é mais fundamental, atravessa o tipo de representação.

Reaproveita TODAS_FONTES do script original (6 fontes: 3 Menor, 2 Maior,
1 mista — ver esse módulo pra detalhe de por que Discurso & Gramática é
tratada à parte).

Uso:
    python scripts/ablacao_leave_one_source_out_atributos.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/atributos_linguisticos/ablacao_leave_one_source_out.txt
"""

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Garante que 'src.features' seja importável mesmo rodando o script direto
# (python scripts/ablacao_leave_one_source_out_atributos.py), igual ao
# padrão já usado em src/modeling/split_data.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features.extract_features import FEATURE_COLUMNS  # noqa: E402

RANDOM_SEED = 42
N_ESTIMATORS = 300

# Mesma lista de scripts/ablacao_leave_one_source_out.py — duplicada aqui
# (não importada) pra manter este script standalone, igual às outras
# variantes de ablação do projeto (ex.:
# ablacao_leave_one_source_out_vocab_compartilhado.py).
FONTES_MENOR = ["CHILDES-PT", "Essay-BR", "Redações do 5º ano"]
FONTES_MAIOR = ["B2W-Reviews", "C-ORAL-BRASIL"]
FONTE_MISTA = "Discurso & Gramática"
TODAS_FONTES = FONTES_MENOR + FONTES_MAIOR + [FONTE_MISTA]


def treinar(train_subset: pd.DataFrame) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, max_depth=None, random_state=RANDOM_SEED, n_jobs=-1
    )
    clf.fit(train_subset[FEATURE_COLUMNS], train_subset["underage"].astype(int))
    return clf


def avaliar_por_fonte(clf, val: pd.DataFrame, lines: list, fonte_excluida: str = None) -> tuple:
    y_val = val["underage"].astype(int)
    pred = clf.predict(val[FEATURE_COLUMNS])

    acc_geral = accuracy_score(y_val, pred)
    f1_geral = f1_score(y_val, pred, average="macro")
    lines.append(f"  Geral (todas as fontes) — Acurácia: {acc_geral:.4f}  |  F1 macro: {f1_geral:.4f}")

    val = val.copy()
    val["previsto"] = pred
    val["acertou"] = val["previsto"].values == y_val.values

    recalls = {}
    for fonte in TODAS_FONTES:
        subset = val[val["source"] == fonte]
        if subset.empty:
            continue
        recall = subset["acertou"].mean()
        recalls[fonte] = (recall, len(subset))
        marca = "  <-- EXCLUÍDA DO TREINO" if fonte == fonte_excluida else ""
        lines.append(f"    {fonte:22s}: recall {recall:.4f}  (n={len(subset):,}){marca}")

    return acc_geral, recalls


def gerar_interpretacao(recalls_controle: dict, resultados_exclusao: dict) -> list:
    linhas = ["\n=== INTERPRETAÇÃO ===", ""]
    linhas.append(
        "Recall da fonte excluída, com todas as fontes no treino vs. sem ela\n"
        "(mesma leitura do teste equivalente em TF-IDF+NB — "
        "outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out.txt):\n"
    )
    for fonte in TODAS_FONTES:
        recall_controle = recalls_controle[fonte][0]
        recall_excluida = resultados_exclusao[fonte]["recalls"][fonte][0]
        linhas.append(f"  {fonte:20s}: {recall_controle:.4f} -> {recall_excluida:.4f} quando excluída")
    linhas.append(
        "\nSe a queda aqui for tão grande quanto no TF-IDF+NB, o confundimento\n"
        "classe/fonte não é peculiaridade do vocabulário — é uma propriedade do\n"
        "PROBLEMA (as fontes diferem sistematicamente em como o texto é escrito,\n"
        "não só em que palavras usa) e persiste mesmo trocando a representação.\n"
        "Se a queda for bem menor, é evidência de que atributos agregados\n"
        "carregam sinal de idade mais transferível entre gêneros textuais do\n"
        "que frequência de palavra crua."
    )
    return linhas


def main():
    t0 = time.perf_counter()
    report_lines = [
        "Ablação leave-one-source-out — Random Forest sobre atributos linguísticos",
        f"n_estimators={N_ESTIMATORS}",
        "Recall = % de linhas dessa fonte que o modelo classificou corretamente",
        "(recall aqui = acurácia por fonte; Discurso & Gramática é mista — ver",
        "scripts/ablacao_leave_one_source_out.py para detalhe).",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    print("\n=== CONTROLE: todas as fontes no treino ===")
    report_lines.append("\n=== CONTROLE: todas as fontes no treino ===")
    clf = treinar(train)
    _, recalls_controle = avaliar_por_fonte(clf, val, report_lines)
    for line in report_lines[-(1 + len(TODAS_FONTES)):]:
        print(line)

    resultados_exclusao = {}
    for fonte in TODAS_FONTES:
        titulo = f"\n=== SEM '{fonte}' NO TREINO ==="
        print(titulo)
        report_lines.append(titulo)

        train_subset = train[train["source"] != fonte]
        print(f"  treino sem '{fonte}': {len(train_subset):,} linhas (era {len(train):,})")
        report_lines.append(f"  treino sem '{fonte}': {len(train_subset):,} linhas (era {len(train):,})")

        clf = treinar(train_subset)
        acc_fonte, recalls_fonte = avaliar_por_fonte(clf, val, report_lines, fonte_excluida=fonte)
        resultados_exclusao[fonte] = {"acc_geral": acc_fonte, "recalls": recalls_fonte}
        for line in report_lines[-(2 + 1 + len(TODAS_FONTES)):]:
            print(line)

    interpretacao = gerar_interpretacao(recalls_controle, resultados_exclusao)
    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/atributos_linguisticos/ablacao_leave_one_source_out.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
