"""
scripts/artigo/gerar_figuras_artigo.py

Figuras do artigo (docs/artigo/artigo.tex), em PDF vetorial, lidas dos
resultados já salvos em outputs/results/. Estilo sóbrio para impressão:
fundo branco, cores da paleta categorical em ordem fixa e, como as figuras
podem ser impressas em tons de cinza, formas de marcador diferentes para
cada série.

  fig_f1_loso.pdf        F1 macro (validação) × média LOSO, todos os modelos
  fig_etapas_construcao.pdf  F1 e LOSO nas composições C2 (6 fontes), C3 (9) e final (8), TF-IDF
  fig_idade_na_fonte.pdf ROC-AUC dentro do mesmo gênero (B2W, D&G, PEUL)
  fig_composicao.pdf     entradas por fonte e classe
  fig_comprimento.pdf    comprimento em palavras, por classe e por fonte
  fig_atributos_fonte.pdf  média de 4 atributos linguísticos por fonte, com a média de cada classe
  fig_fontes.pdf         etapas da escolha das fontes, com modalidade, classe e tipo de idade de cada uma

Uso:
    python scripts/artigo/gerar_figuras_artigo.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

RES = Path("outputs/results")
DADOS = Path("data/final/textage_pt_splits.csv")
OUT = Path("docs/artigo/figuras")

AZUL, LARANJA, AQUA, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TINTA, TINTA_2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"
CINZA = "#a3a29d"

# Classe: laranja liso = menor, azul hachurado = maior, cinza = fonte mista (distinguíveis em tons de cinza)
COR_CLASSE = {"menor": LARANJA, "maior": AZUL, "misto": CINZA}
HACHURA = {"menor": None, "maior": "////", "misto": None}
NOME_FONTE = {"B2W-Reviews": "B2W-Reviews01", "Redações do 5º ano": "PROPOR 2024"}
MODALIDADE = {"B2W-Reviews": "escrita", "CHILDES-PT": "fala", "PEUL-1980": "fala", "Olimpíada": "escrita",
              "C-ORAL-BRASIL": "fala", "Essay-BR": "escrita", "SP2010": "fala", "Discurso & Gramática": "fala e escrita",
              "Redações do 5º ano": "escrita"}
CURTO = {"B2W-Reviews": "B2W", "CHILDES-PT": "CHILDES", "PEUL-1980": "PEUL", "C-ORAL-BRASIL": "C-ORAL",
         "Discurso & Gramática": "D&G", "Redações do 5º ano": "PROPOR"}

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
    tfidf = pd.read_csv(RES / "dataset_oficial/v3.csv")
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
    # pontos quase sobrepostos: RL e SVM sobre atributos (um acima, outro abaixo); NB e RF do TF-IDF à esquerda,
    # para não cobrir RL do TF-IDF e RF dos atributos
    deslocamento = {("atrib", "RL"): (5, 3), ("atrib", "SVM"): (5, -9), ("tfidf", "NB"): (-17, -3),
                    ("tfidf", "RF"): (-16, -3)}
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
    ax.set_xlim(0.45, 0.9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.set_ylim(0.3, 0.75)
    ax.legend(loc="upper left", fontsize=7.5, handletextpad=0.3)
    salvar(fig, "fig_f1_loso")


def fig_etapas_construcao():
    etapas = {"C2": "v1_6fontes", "C3": "v2", "Final": "v3"}
    vs = [pd.read_csv(RES / f"dataset_oficial/{v}.csv").set_index("algoritmo") for v in etapas.values()]
    # LOSO médio nas 5 fontes presentes em C2, C3 e Final (as 6 de C2 sem o Essay-BR)
    comuns = ["CHILDES-PT", "Redações do 5º ano", "B2W-Reviews", "C-ORAL-BRASIL", "Discurso & Gramática"]
    for v in vs:
        v["loso_comuns"] = v[[f"loso_{f}" for f in comuns]].mean(axis=1)
    cores = {"Naive Bayes": AZUL, "Regressão Logística": LARANJA, "SVM linear": AQUA, "Random Forest": AMARELO}
    marcas = {"Naive Bayes": "o", "Regressão Logística": "s", "SVM linear": "D", "Random Forest": "^"}

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.8), sharey=False)
    paineis = [("f1_val", "F1 macro na validação"), ("loso_comuns", "Média LOSO (5 fontes presentes em C2, C3 e Final)")]
    for ax, (col, titulo) in zip(axes, paineis):
        estilo(ax)
        for alg in cores:
            ys = [v.loc[alg, col] for v in vs]
            ax.plot(range(len(vs)), ys, color=cores[alg], linewidth=2, marker=marcas[alg], markersize=6,
                     markeredgecolor="white", label=alg)
        ax.set_xticks(range(len(vs)), list(etapas))
        ax.set_xlim(-0.3, len(vs) - 0.7)
        ax.set_title(titulo, fontsize=9, color=TINTA, pad=6)
    for ax, col in zip(axes, ["f1_val", "loso_comuns"]):
        vals = pd.concat([v[col] for v in vs])
        ax.set_ylim(vals.min() - 0.03, vals.max() + 0.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.07),
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    salvar(fig, "fig_etapas_construcao")



def fig_idade_na_fonte():
    pasta = RES / "tfidf_naive_bayes"
    b2w = ler_auc(pasta / "experimento_b2w_idade_real.txt")[:2]
    dg = ler_auc(pasta / "experimento_dg_idade_real.txt")[:2]
    peul_txt = (pasta / "experimento_peul_idade_real.txt").read_text(encoding="utf-8")
    peul = [float(x) for x in re.findall(r"ROC-AUC médio ([\d.]+)", peul_txt)]
    dobras = [[float(v) for v in s.split(", ")] for s in re.findall(r"dobras: ([\d., ]+)\)", peul_txt)]
    # IC 95% por bootstrap agrupado (scripts/artigo/ic_idade_na_fonte.py): {(fonte, modo): (inf, sup)}
    ic = {}
    for linha in (pasta / "ic_idade_na_fonte.txt").read_text(encoding="utf-8").splitlines()[4:]:
        fonte, modo, _, inf, sup = [c.strip() for c in linha.split("|")][:5]
        ic[(fonte, modo)] = (float(inf), float(sup))

    fontes = ["B2W-Reviews01", "Discurso & Gramática", "PEUL-1980\n(validação cruzada)"]
    valores = {"Distribuição natural": [b2w[0], dg[0], peul[0]], "Treino balanceado": [b2w[1], dg[1], peul[1]]}
    modos = {"Distribuição natural": "natural", "Treino balanceado": "balanceado"}
    cores = {"Distribuição natural": AZUL, "Treino balanceado": LARANJA}

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    estilo(ax)
    larg = 0.34
    for j, (nome, vals) in enumerate(valores.items()):
        xs = [i + (j - 0.5) * (larg + 0.02) for i in range(len(fontes))]
        ax.bar(xs, [v - 0.5 for v in vals], bottom=0.5, width=larg, color=cores[nome], label=nome, zorder=2)
        # intervalo de confiança no B2W e no D&G
        ics = [ic[(f, modos[nome])] for f in ["B2W-Reviews", "Discurso & Gramática"]]
        ax.errorbar(xs[:2], vals[:2], yerr=[[v - i for v, (i, _) in zip(vals, ics)], [s - v for v, (_, s) in zip(vals, ics)]],
                    fmt="none", ecolor=TINTA, elinewidth=0.8, capsize=2.5, zorder=3,
                    label="IC 95%" if j == 1 else None)
        # rótulo acima do IC (B2W, D&G) ou da dobra mais alta (PEUL), para não cobrir as marcas
        tetos = [s for _, s in ics] + [max(vals[2], max(dobras[j]))]
        for x, v, t in zip(xs, vals, tetos):
            ax.text(x, t + 0.006, f"{v:.3f}".replace(".", ","), ha="center", va="bottom", fontsize=7.5, color=TINTA)
        # dispersão das 5 dobras do PEUL sobre a barra correspondente
        ax.scatter([xs[2]] * len(dobras[j]), dobras[j], s=10, color="white", edgecolor=TINTA,
                   linewidth=0.6, zorder=3, label="Dobras do PEUL-1980" if j == 1 else None)
    ax.axhline(0.5, color=TINTA_2, linewidth=0.8, linestyle="--", label="Nível do acaso (0,5)")
    ax.set_xticks(range(len(fontes)), fontes)
    ax.set_ylim(0.48, 0.86)
    ax.set_ylabel("ROC-AUC")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, handletextpad=0.3, columnspacing=1.0)
    salvar(fig, "fig_idade_na_fonte")


def num(v, casas=0):
    """Número no padrão brasileiro: 30.354 / 0,85."""
    t = f"{v:,.{casas}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def ler_dados():
    df = pd.read_csv(DADOS)
    df["classe"] = np.where(df["underage"], "menor", "maior")
    frac = df.groupby("source")["underage"].mean()
    classe_fonte = {f: "menor" if v > 0.95 else "maior" if v < 0.05 else "misto" for f, v in frac.items()}
    ordem = df["source"].value_counts().index.tolist()  # maior -> menor
    return df, classe_fonte, ordem


def legenda_classes(fig_ou_ax, rotulos, **kw):
    handles = [Patch(facecolor=COR_CLASSE[c], hatch=HACHURA[c], edgecolor="white", linewidth=0, label=r)
               for c, r in rotulos]
    fig_ou_ax.legend(handles=handles, fontsize=7.5, handletextpad=0.4, columnspacing=1.2, **kw)


def fig_composicao(df, classe_fonte, ordem):
    cont = df.groupby(["source", "classe"]).size().unstack(fill_value=0).reindex(ordem[::-1])
    nomes = [f"{NOME_FONTE.get(f, f)} ({MODALIDADE[f]})" for f in cont.index]

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    estilo(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRADE, linewidth=0.6)
    esq = np.zeros(len(cont))
    for c in ["maior", "menor"]:
        ax.barh(nomes, cont[c], left=esq, height=0.68, color=COR_CLASSE[c], hatch=HACHURA[c],
                edgecolor="white", linewidth=0.8, zorder=2)
        esq += cont[c].to_numpy()
    for y, t in enumerate(esq):
        ax.text(t + esq.max() * 0.012, y, num(t), va="center", fontsize=7, color=TINTA_2)
    ax.set_yticks(range(len(nomes)), nomes)  # rótulos fixos no lugar do formatador numérico do estilo()
    ax.set_xlim(0, esq.max() * 1.13)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.set_xlabel("Número de entradas")
    legenda_classes(ax, [("menor", "Menor de idade"), ("maior", "Maior de idade")], loc="lower right")
    salvar(fig, "fig_composicao")


def fig_comprimento(df, classe_fonte, ordem):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})

    estilo(ax1)
    bins = np.arange(0, 102, 2)
    estilos = {"menor": dict(color=LARANJA, linestyle="-"), "maior": dict(color=AZUL, linestyle="--")}
    for c, rot in [("menor", "Menor de idade"), ("maior", "Maior de idade")]:
        ax1.hist(df.loc[df["classe"] == c, "n_words"].clip(upper=100), bins=bins, density=True,
                 histtype="step", linewidth=1.3, label=rot, **estilos[c])
    ax1.set_xlabel("Palavras por entrada")
    ax1.set_ylabel("Proporção das entradas")
    ax1.set_xlim(0, 100)
    ax1.legend(loc="upper right", fontsize=7.5, handlelength=1.8)

    fontes = ordem[::-1]
    dados = [df.loc[df["source"] == f, "n_words"] for f in fontes]
    bp = ax2.boxplot(dados, vert=False, showfliers=False, patch_artist=True, widths=0.6,
                     medianprops={"color": TINTA, "linewidth": 1.2}, whiskerprops={"color": TINTA_2, "linewidth": 0.7},
                     capprops={"color": TINTA_2, "linewidth": 0.7}, boxprops={"linewidth": 0})
    for caixa, f in zip(bp["boxes"], fontes):
        c = classe_fonte[f]
        caixa.set(facecolor=COR_CLASSE[c], hatch=HACHURA[c], edgecolor="white")
    estilo(ax2)
    ax2.set_yticks(range(1, len(fontes) + 1), [CURTO.get(f, f) for f in fontes])
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color=GRADE, linewidth=0.6)
    ax2.tick_params(axis="y", length=0, labelsize=7.5)
    ax2.set_xlabel("Palavras por entrada")
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 2)))
    legenda_classes(fig, [("menor", "Fonte de menores"), ("maior", "Fonte de maiores"), ("misto", "Fonte mista")],
                    loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    salvar(fig, "fig_comprimento")


def fig_atributos_fonte(df, classe_fonte, ordem):
    atributos = [("avg_sentence_length", "Palavras por sentença", 0),
                 ("avg_syllables_per_word", "Sílabas por palavra", 1),
                 ("first_person_ratio", "Proporção de pronomes de 1ª pessoa", 2),
                 ("uppercase_ratio", "Proporção de letras maiúsculas", 2)]
    medias_f = df.groupby("source")[[a for a, _, _ in atributos]].mean().reindex(ordem)
    medias_c = df.groupby("classe")[[a for a, _, _ in atributos]].mean()

    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.4))
    for ax, (a, titulo, casas) in zip(axes.flat, atributos):
        estilo(ax)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, k=casas: num(v, k) if v else "0"))
        for x, f in enumerate(ordem):
            c = classe_fonte[f]
            ax.bar(x, medias_f.loc[f, a], width=0.72, color=COR_CLASSE[c], hatch=HACHURA[c],
                   edgecolor="white", linewidth=0.6, zorder=2)
        for c, ls in [("menor", "-"), ("maior", "--")]:
            ax.axhline(medias_c.loc[c, a], color=TINTA, linewidth=0.8, linestyle=ls, zorder=3)
        ax.set_xticks(range(len(ordem)), [CURTO.get(f, f) for f in ordem], rotation=45, ha="right",
                      rotation_mode="anchor", fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_title(titulo, fontsize=8.5, color=TINTA, pad=4)
    handles = [Patch(facecolor=COR_CLASSE[c], hatch=HACHURA[c], edgecolor="white", linewidth=0, label=r)
               for c, r in [("menor", "Fonte de menores"), ("maior", "Fonte de maiores"), ("misto", "Fonte mista")]]
    handles += [Line2D([], [], color=TINTA, linewidth=0.8, linestyle="-", label="Média dos menores"),
                Line2D([], [], color=TINTA, linewidth=0.8, linestyle="--", label="Média dos maiores")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, handletextpad=0.4, columnspacing=1.0,
               handlelength=1.6, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2)
    salvar(fig, "fig_atributos_fonte")


# Etapas da escolha das fontes (metadados, não dependem dos resultados).
# Cada fonte: (nome, modalidade, classes presentes, situação). "menor-" marca a classe com menos de 5% da fonte.
# Situação: True = no conjunto final; "retirada" = não mantida no conjunto final.
ETAPAS_FONTES = [
    ("Etapa 1", "conjunto inicial", [
        ("CHILDES-PT", "fala", ["menor"], True),
        ("Essay-BR", "escrita", ["menor"], "retirada"),
        ("PROPOR 2024", "escrita", ["menor"], True),
        ("B2W-Reviews01", "escrita", ["menor-", "maior"], True),
    ]),
    ("Etapa 2", "mais fontes de adultos", [
        ("C-ORAL-BRASIL", "fala", ["menor-", "maior"], True),
        ("Discurso & Gramática", "fala e escrita", ["menor", "maior"], True),
    ]),
    ("Etapa 3", "mais fala e escrita", [
        ("Olimpíada", "escrita", ["menor"], True),
        ("PEUL-1980", "fala", ["menor", "maior"], True),
        ("SP2010", "fala", ["maior"], True),
    ]),
]


def fig_fontes(df):
    """Uma linha por fonte, agrupadas pela etapa de entrada; a barra cobre as composições em que a fonte está."""
    from matplotlib.patches import FancyBboxPatch

    composicoes = [("C1", "4 fontes"), ("C2", "6 fontes"), ("C3", "9 fontes"),
                   ("Final", f"{df['source'].nunique()} fontes")]
    x_nome, x_modal, x_classe = 1.0, 28.0, 46.5
    x_col = [60.0, 72.0, 84.0, 96.0]
    meia = 5.2  # meia largura da célula de cada composição
    passo, sep = 1.0, 0.55  # altura de cada linha e espaço extra entre etapas

    linhas = []  # (y, etapa, fonte)
    y = 0.0
    for e, (_, _, fontes) in enumerate(ETAPAS_FONTES):
        if e:
            y -= sep
        for f in fontes:
            linhas.append((y, e, f))
            y -= passo
    y_min = y + passo

    fig, ax = plt.subplots(figsize=(6.0, 2.75))
    ax.set_xlim(-1, 103)
    ax.set_ylim(y_min - 0.9, 2.1)
    ax.axis("off")

    # cabeçalho
    for xc, (nome, sub) in zip(x_col, composicoes):
        ax.text(xc, 1.55, nome, ha="center", va="center", fontsize=8, color=TINTA, fontweight="bold")
        ax.text(xc, 0.95, sub, ha="center", va="center", fontsize=6.5, color=TINTA_2)
    for xh, txt in [(x_nome, "Fonte"), (x_modal, "Modalidade"), (x_classe - 1.2, "Classes")]:
        ax.text(xh, 1.25, txt, ha="left", va="center", fontsize=7, color=TINTA_2, fontweight="bold")
    ax.plot([0, 102], [0.55, 0.55], color=TINTA_2, linewidth=0.6)
    # faixa de fundo da composição final
    ax.add_patch(FancyBboxPatch((x_col[3] - meia, y_min - 0.55), 2 * meia, 2.45 - (y_min - 0.55),
                                boxstyle="round,pad=0,rounding_size=0.6", facecolor="#f4f3f0",
                                edgecolor="none", zorder=0))

    etapa_anterior = None
    for y, e, (nome, modal, classes, entrou) in linhas:
        if e != etapa_anterior and etapa_anterior is not None:
            ax.plot([0, 102], [y + passo / 2 + sep / 2] * 2, color=GRADE, linewidth=0.6)
        etapa_anterior = e
        mantida = entrou is True
        cor_txt = TINTA if mantida else CINZA
        ax.text(x_nome, y, nome, ha="left", va="center", fontsize=7, color=cor_txt)
        if not mantida:
            ax.text(x_col[3], y, "não mantida", ha="center", va="center", fontsize=6, color=TINTA_2, style="italic")
        ax.text(x_modal, y, modal, ha="left", va="center", fontsize=6.5, color=CINZA if not mantida else TINTA_2,
                style="italic")
        for k, c in enumerate(classes):
            tam = 9 if c.endswith("-") else 26
            ax.scatter([x_classe + k * 2.6], [y], s=tam, color=COR_CLASSE[c.rstrip("-")] if mantida else "white",
                       edgecolor="white" if mantida else CINZA, linewidth=0.7, zorder=3)
        fim = 3 if mantida else 2
        x0, x1 = x_col[e] - meia + 0.8, x_col[fim] + meia - 0.8
        ax.add_patch(FancyBboxPatch((x0, y - 0.17), x1 - x0, 0.34, boxstyle="round,pad=0,rounding_size=0.17",
                                    facecolor=TINTA_2 if mantida else "white", edgecolor=TINTA_2 if mantida else CINZA,
                                    linewidth=0.7, zorder=2))

    handles = [Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=COR_CLASSE[c],
                      markeredgecolor="white", label=r) for c, r in [("menor", "menores"), ("maior", "adultos")]]
    handles.append(Patch(facecolor=TINTA_2, edgecolor=TINTA_2, label="fonte presente na composição"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=7,
              handletextpad=0.4, columnspacing=1.6, frameon=False)
    salvar(fig, "fig_fontes")


def main():
    dados = ler_dados()
    fig_fontes(dados[0])
    fig_f1_loso()
    fig_etapas_construcao()
    fig_idade_na_fonte()
    fig_composicao(*dados)
    fig_comprimento(*dados)
    fig_atributos_fonte(*dados)


if __name__ == "__main__":
    main()
