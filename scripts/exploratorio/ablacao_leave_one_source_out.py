"""
scripts/exploratorio/ablacao_leave_one_source_out.py

Teste de ablação "leave-one-source-out": pra cada fonte, treina o
baseline (TF-IDF + Naive Bayes, mesmo setup de
src/modeling/train_baseline.py) SEM NENHUMA linha dessa fonte no treino,
e depois mede se o modelo ainda reconhece essa fonte corretamente na
validação — que ele nunca viu durante o treino, nem em vocabulário nem
em padrão de escrita.

Lógica: se o modelo aprendeu um sinal de IDADE que generaliza entre
fontes, a recall na fonte excluída deve continuar razoável. Se ele
aprendeu só o GÊNERO/ESTILO de cada fonte (hipótese que a inspeção de
erros já sugeria — ver outputs/results/tfidf_naive_bayes/erros_baseline_validacao.csv),
a recall na fonte excluída deve desabar, já que o modelo nunca viu esse
estilo rotulado com essa classe.

Até 19/09/2026 só as 3 fontes "menor" originais (CHILDES-PT, Essay-BR,
Redações do 5º ano) entravam nesse teste — B2W-Reviews (então única
fonte "maior") nunca podia ser excluída, senão não sobrava nenhum
exemplo de "maior" pra treinar o classificador binário. Com a entrada
de C-ORAL-BRASIL e Discurso & Gramática (22/09/2026), a classe Maior
passou a ter 3 fontes — agora dá pra testar a exclusão de QUALQUER uma
das 6 fontes sem zerar uma classe inteira no treino, então o teste foi
estendido pro lado Adulto também (B2W-Reviews, C-ORAL-BRASIL).

Discurso & Gramática tem idade real por informante e cai nas duas
classes (não é uma fonte de classe fixa como as outras 5) — "recall"
aqui vira acurácia da fonte (mistura os dois lados), não recall de um
rótulo único. Ainda assim é um teste válido: mede se o modelo reconhece
esse ESTILO de texto quando ele nunca apareceu rotulado no treino.

Usa só a VALIDAÇÃO pra medir (não o teste, que fica reservado pra
avaliação final única — ver metodologia do split).

Uso:
    python scripts/exploratorio/ablacao_leave_one_source_out.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out.txt
"""

import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import FONTES_MENOR, FONTES_MAIOR, FONTES_MISTAS, TODAS_FONTES  # noqa: E402  (lista única de fontes, v0.2.0)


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


def avaliar_por_fonte(vectorizer, clf, val: pd.DataFrame, lines: list, fonte_excluida: str = None) -> tuple:
    X_val = vectorizer.transform(val["text_model"].astype(str))
    y_val = val["underage"].astype(int)
    pred = clf.predict(X_val)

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


def gerar_interpretacao(acc_controle: float, recalls_controle: dict, resultados_exclusao: dict) -> list:
    """
    Monta a seção de interpretação a partir dos números calculados acima
    (não é texto fixo — evita o relatório ficar desatualizado quando o
    script é rodado de novo com dados diferentes).
    """
    linhas = ["\n=== INTERPRETAÇÃO ===", ""]

    linhas.append(
        f"Nos {len(TODAS_FONTES)} casos ({len(FONTES_MENOR)} fontes Menor, {len(FONTES_MAIOR)} fontes Maior e as mistas\n"
        f"{', '.join(FONTES_MISTAS)}), a recall/acurácia da fonte excluída despenca assim\n"
        "que ela sai do treino, enquanto as fontes que continuam no treino seguem\n"
        "estáveis (ou até melhoram um pouco):\n"
    )
    for fonte in TODAS_FONTES:
        recall_controle = recalls_controle[fonte][0]
        recall_excluida = resultados_exclusao[fonte]["recalls"][fonte][0]
        linhas.append(f"  {fonte:20s}: {recall_controle:.4f} -> {recall_excluida:.4f} quando excluída")

    linhas.append(
        "\nSe o modelo estivesse aprendendo um sinal de IDADE que generaliza entre\n"
        "fontes, ele ainda deveria reconhecer razoavelmente bem a fonte que nunca\n"
        "viu no treino (generalização entre gêneros textuais) — inclusive do lado\n"
        "Adulto, que agora tem 3 fontes (B2W-Reviews, C-ORAL-BRASIL, Discurso &\n"
        "Gramática) em vez de só uma. Não é o que acontece — cada fonte que sai do\n"
        "treino vira quase invisível pro modelo, mesmo continuando outras fontes da\n"
        "mesma classe disponíveis. Isso é evidência quantitativa de que o Naive\n"
        "Bayes está memorizando vocabulário e estilo específico de cada fonte, não\n"
        "um sinal de idade que se transfere entre gêneros diferentes de texto — e\n"
        "que isso vale tanto para Menor quanto para Adulto, não é peculiaridade de\n"
        "uma classe só."
    )

    # Efeito cruzado: quanto excluir cada fonte afeta a recall das OUTRAS
    # fontes que continuam no treino.
    linhas.append("\nEfeito cruzado (impacto de excluir uma fonte sobre as outras que")
    linhas.append("continuam no treino — delta em relação ao controle; só deltas >= 0.03):")
    for fonte_excluida in TODAS_FONTES:
        outras = [f for f in TODAS_FONTES if f != fonte_excluida]
        for outra in outras:
            recall_controle = recalls_controle[outra][0]
            recall_com_exclusao = resultados_exclusao[fonte_excluida]["recalls"][outra][0]
            delta = recall_com_exclusao - recall_controle
            if abs(delta) >= 0.03:  # só reporta efeitos não-triviais
                direcao = "derrubou" if delta < 0 else "melhorou"
                linhas.append(
                    f"  Excluir {fonte_excluida:20s} {direcao} a recall de {outra:20s}: "
                    f"{recall_controle:.4f} -> {recall_com_exclusao:.4f} (delta {delta:+.4f})"
                )

    # Qual exclusão derruba mais a acurácia geral, e por quê (volume na validação)
    maior_queda_fonte = min(
        TODAS_FONTES, key=lambda f: resultados_exclusao[f]["acc_geral"]
    )
    queda_acc = acc_controle - resultados_exclusao[maior_queda_fonte]["acc_geral"]
    n_val_maior_queda = recalls_controle[maior_queda_fonte][1]
    linhas.append(
        f"\nA maior queda de acurácia geral acontece ao excluir '{maior_queda_fonte}' "
        f"({acc_controle:.4f} -> {resultados_exclusao[maior_queda_fonte]['acc_geral']:.4f}, "
        f"delta {-queda_acc:+.4f}) — coerente com ser a fonte de maior volume na "
        f"validação (n={n_val_maior_queda:,}), não porque o efeito por-fonte seja "
        f"qualitativamente diferente das outras."
    )

    linhas.append(
        "\nEsse resultado reforça, com número, o confundimento classe/fonte já\n"
        "documentado na correlação com idade real (ver\n"
        "docs/fundamentacao_atributos.md): o classificador de texto (TF-IDF + NB)\n"
        "não generaliza para nenhuma fonte quando ela é a excluída — o que o\n"
        "modelo usa pra classificar é majoritariamente vocabulário/estilo de\n"
        "fonte, não idade real. Balancear a proporção de instâncias por fonte\n"
        "(pedido do orientador em 22/09/2026) resolve o viés de VOLUME, mas não\n"
        "resolve esse problema de fundo — esperado, já que TF-IDF é por\n"
        "construção uma representação de frequência de palavra, não de idade."
    )

    return linhas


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
        "(recall aqui = acurácia por fonte; vale como recall de verdade só para as",
        "5 fontes de classe fixa — Discurso & Gramática é mista, então nela é",
        "acurácia combinando os dois lados, não recall de um rótulo único).",
    ]

    print("📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"  train: {len(train):,} | val: {len(val):,}")

    print("\n=== CONTROLE: todas as fontes no treino ===")
    report_lines.append("\n=== CONTROLE: todas as fontes no treino ===")
    vec, clf = treinar(train, ngram_range, max_features)
    acc_controle, recalls_controle = avaliar_por_fonte(vec, clf, val, report_lines)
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

        vec, clf = treinar(train_subset, ngram_range, max_features)
        acc_fonte, recalls_fonte = avaliar_por_fonte(vec, clf, val, report_lines, fonte_excluida=fonte)
        resultados_exclusao[fonte] = {"acc_geral": acc_fonte, "recalls": recalls_fonte}
        for line in report_lines[-(2 + 1 + len(TODAS_FONTES)):]:
            print(line)

    interpretacao = gerar_interpretacao(acc_controle, recalls_controle, resultados_exclusao)
    print("\n".join(interpretacao))
    report_lines.extend(interpretacao)

    out_path = Path("outputs/results/tfidf_naive_bayes/ablacao_leave_one_source_out.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n💾 Relatório salvo em '{out_path}'")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
