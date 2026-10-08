"""
scripts/gerar_figuras_artigo.py

Figuras do artigo (docs/artigo/artigo.tex), em PDF vetorial, lidas dos
resultados já salvos em outputs/results/. Estilo sóbrio para impressão:
fundo branco, cores da paleta categorical em ordem fixa e, como as figuras
podem ser impressas em tons de cinza, formas de marcador diferentes para
cada série.

  fig_f1_loso.pdf        F1 macro (validação) × média LOSO, todos os modelos
  fig_v1_v2.pdf          F1 e LOSO (6 fontes originais) na v1 e na v2, TF-IDF
  fig_idade_na_fonte.pdf ROC-AUC dentro do mesmo gênero (B2W, D&G, PEUL)

Uso:
    python scripts/gerar_figuras_artigo.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

RES = Path("outputs/results")
OUT = Path("docs/artigo/figuras")

AZUL, LARANJA, AQUA, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TINTA, TINTA_2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": TINTA_2,
    "axes.labelcolor": TINTA,
    "axes.linewidth": 0.6,
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def estilo(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    virgula = FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.yaxis.set_major_formatter(virgula)


def salvar(fig, nome):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{nome}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{nome}.png", bbox_inches="tight", dpi=200)  # só para conferência
    plt.close(fig)
    print(f"💾 {OUT / nome}.pdf")


def ler_auc(path: Path) -> list:
    """ROC-AUC na ordem em que aparecem no relatório (natural, balanceado)."""
    return [float(x) for x in re.findall(r"ROC-AUC\s+:\s+([\d.]+)", path.read_text(encoding="utf-8"))]


def fig_f1_loso():
    tfidf = pd.read_csv(RES / "dataset_oficial/v2.csv")
    atrib = pd.read_csv(RES / "atributos_linguisticos/comparacao_algoritmos.csv")
    bert_norm = pd.read_csv(RES / "transformer_bert-base-portuguese-cased_normalizado/loso.csv")
    bert_orig = pd.read_csv(RES / "transformer_bert-base-portuguese-cased/loso.csv")

    def f1_bert(pasta):
        txt = (RES / pasta / "relatorio.txt").read_text(encoding="utf-8")
        return float(re.findall(r"'eval_f1_macro': ([\d.]+)", txt)[-1])

    siglas = {"Naive Bayes": "NB", "Regressão Logística": "RL", "SVM linear": "SVM", "Random Forest": "RF"}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    estilo(ax)
    ax.grid(axis="x", color=GRADE, linewidth=0.6)

    ax.scatter(tfidf["f1_val"], tfidf["loso_media_todas"], s=42, marker="o", color=AZUL,
               edgecolor="white", linewidth=0.8, label="TF-IDF", zorder=3)
    ax.scatter(atrib["f1_val"], atrib["loso_media"], s=42, marker="s", color=LARANJA,
               edgecolor="white", linewidth=0.8, label="Atributos linguísticos", zorder=3)
    # RL e SVM sobre atributos caem quase no mesmo ponto: um rótulo acima, outro abaixo
    deslocamento = {("atrib", "RL"): (5, 3), ("atrib", "SVM"): (5, -9)}
    for df, col_y, rep in [(tfidf, "loso_media_todas", "tfidf"), (atrib, "loso_media", "atrib")]:
        for _, r in df.iterrows():
            sigla = siglas[r["algoritmo"]]
            ax.annotate(sigla, (r["f1_val"], r[col_y]), xytext=deslocamento.get((rep, sigla), (5, -3)),
                        textcoords="offset points", fontsize=7.5, color=TINTA_2)

    x_n, y_n = f1_bert("transformer_bert-base-portuguese-cased_normalizado"), bert_norm["acerto"].mean()
    x_o, y_o = f1_bert("transformer_bert-base-portuguese-cased"), bert_orig["acerto"].mean()
    ax.annotate("", xy=(x_n, y_n), xytext=(x_o, y_o),
                arrowprops=dict(arrowstyle="->", color=TINTA_2, linewidth=0.8, shrinkA=6, shrinkB=6))
    ax.scatter([x_n], [y_n], s=55, marker="D", color=AQUA, edgecolor="white", linewidth=0.8,
               label="BERTimbau (texto normalizado)", zorder=3)
    ax.scatter([x_o], [y_o], s=55, marker="D", facecolor="white", edgecolor=AQUA, linewidth=1.4,
               label="BERTimbau (texto original)", zorder=3)

    ax.set_xlabel("F1 macro na validação (todas as fontes no treino)")
    ax.set_ylabel("Média do acerto no leave-one-source-out")
    ax.set_xlim(0.48, 0.92)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.set_ylim(0.3, 0.75)
    ax.legend(loc="upper left", fontsize=7.5, handletextpad=0.3)
    salvar(fig, "fig_f1_loso")


def fig_v1_v2():
    v1 = pd.read_csv(RES / "dataset_oficial/v1_6fontes.csv").set_index("algoritmo")
    v2 = pd.read_csv(RES / "dataset_oficial/v2.csv").set_index("algoritmo")
    cores = {"Naive Bayes": AZUL, "Regressão Logística": LARANJA, "SVM linear": AQUA, "Random Forest": AMARELO}
    marcas = {"Naive Bayes": "o", "Regressão Logística": "s", "SVM linear": "D", "Random Forest": "^"}

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=False)
    paineis = [("f1_val", "F1 macro na validação"), ("loso_media_originais", "Média LOSO (6 fontes originais)")]
    for ax, (col, titulo) in zip(axes, paineis):
        estilo(ax)
        for alg in cores:
            ys = [v1.loc[alg, col], v2.loc[alg, col]]
            ax.plot([0, 1], ys, color=cores[alg], linewidth=2, marker=marcas[alg], markersize=6,
                     markeredgecolor="white", label=alg)
        ax.set_xticks([0, 1], ["v1 (6 fontes)", "v2 (9 fontes)"])
        ax.set_xlim(-0.25, 1.25)
        ax.set_title(titulo, fontsize=9, color=TINTA, pad=6)
    axes[0].set_ylim(0.78, 0.93)
    axes[1].set_ylim(0.2, 0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.07),
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    salvar(fig, "fig_v1_v2")


def fig_idade_na_fonte():
    pasta = RES / "tfidf_naive_bayes"
    b2w = ler_auc(pasta / "experimento_b2w_idade_real.txt")[:2]
    dg = ler_auc(pasta / "experimento_dg_idade_real.txt")[:2]
    peul_txt = (pasta / "experimento_peul_idade_real.txt").read_text(encoding="utf-8")
    peul = [float(x) for x in re.findall(r"ROC-AUC médio ([\d.]+)", peul_txt)]
    dobras = [[float(v) for v in s.split(", ")] for s in re.findall(r"dobras: ([\d., ]+)\)", peul_txt)]

    fontes = ["B2W-Reviews01", "Discurso & Gramática", "PEUL-1980\n(validação cruzada)"]
    valores = {"Distribuição natural": [b2w[0], dg[0], peul[0]], "Treino balanceado": [b2w[1], dg[1], peul[1]]}
    cores = {"Distribuição natural": AZUL, "Treino balanceado": LARANJA}

    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    estilo(ax)
    larg = 0.34
    for j, (nome, vals) in enumerate(valores.items()):
        xs = [i + (j - 0.5) * (larg + 0.02) for i in range(len(fontes))]
        ax.bar(xs, [v - 0.5 for v in vals], bottom=0.5, width=larg, color=cores[nome], label=nome, zorder=2)
        # no PEUL o rótulo vai acima da dobra mais alta, para não cobrir os pontos
        tetos = vals[:2] + [max(vals[2], max(dobras[j]))]
        for x, v, t in zip(xs, vals, tetos):
            ax.text(x, t + 0.006, f"{v:.3f}".replace(".", ","), ha="center", va="bottom", fontsize=7.5, color=TINTA)
        # dispersão das 5 dobras do PEUL sobre a barra correspondente
        ax.scatter([xs[2]] * len(dobras[j]), dobras[j], s=10, color="white", edgecolor=TINTA,
                   linewidth=0.6, zorder=3, label="Dobras do PEUL-1980" if j == 1 else None)
    ax.axhline(0.5, color=TINTA_2, linewidth=0.8, linestyle="--", label="Chute aleatório (0,5)")
    ax.set_xticks(range(len(fontes)), fontes)
    ax.set_ylim(0.48, 0.75)
    ax.set_ylabel("ROC-AUC")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, handletextpad=0.3, columnspacing=1.0)
    salvar(fig, "fig_idade_na_fonte")


def main():
    fig_f1_loso()
    fig_v1_v2()
    fig_idade_na_fonte()


if __name__ == "__main__":
    main()
