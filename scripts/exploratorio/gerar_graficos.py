"""
scripts/exploratorio/gerar_graficos.py

Gera os gráficos de TODOS os experimentos a partir dos resultados já
salvos em outputs/results/ (não treina nada — só lê e plota). Cada
experimento vai pra sua própria pasta em outputs/plots/<experimento>/, e
um índice (outputs/plots/LEIAME.md) diz o que tem em cada pasta.

Experimentos que salvam .csv são lidos direto; os mais antigos só salvam
.txt, e aqui os números são extraídos dos blocos "=== TÍTULO ===" do
relatório (formato comum a todos os scripts de scripts/).

Se o resultado de um experimento não existir ainda, o gráfico dele é
pulado com um aviso — rode o script do experimento e depois este de novo.
Gráficos do dataset (outputs/plots/dataset/) leem
data/final/textage_pt_prepared.parquet e os CSVs de
src/features/evaluate_features.py.

Uso:
    python scripts/exploratorio/gerar_graficos.py
"""

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

RES = Path("outputs/results")
PLOTS = Path("outputs/plots")

# --- paleta (categórica em ordem fixa; cor acompanha a entidade) ---
AZUL, LARANJA, AQUA, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TEXTO, TEXTO2, GRADE, SUPERFICIE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
COR_ALGORITMO = {"Naive Bayes": AZUL, "Regressão Logística": LARANJA, "SVM linear": AQUA, "Random Forest": AMARELO}
SEQ_AZUL = LinearSegmentedColormap.from_list(
    "seq_azul", ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import FONTES_V1, TODAS_FONTES  # noqa: E402

FONTES = TODAS_FONTES  # 8 fontes do dataset v0.3.0; FONTES_V1 = as 6 da v0.1.0 (testes em memória sobre a v1)
CURTO = {"CHILDES-PT": "CHILDES", "Essay-BR": "Essay-BR", "Redações do 5º ano": "Redações 5º",
         "B2W-Reviews": "B2W", "C-ORAL-BRASIL": "C-ORAL", "Discurso & Gramática": "D&G",
         "Olimpíada": "Olimpíada", "SP2010": "SP2010", "PEUL-1980": "PEUL"}
# cor fixa por fonte (paleta categórica na ordem de referência; Essay-BR em cinza, é a fonte "controle"
# nos testes do Essay-BR e nunca aparece junto com as outras 8 nesses gráficos)
COR_FONTE = {"B2W-Reviews": AZUL, "CHILDES-PT": LARANJA, "Discurso & Gramática": AQUA,
             "Redações do 5º ano": AMARELO, "Olimpíada": "#e87ba4", "PEUL-1980": "#008300",
             "C-ORAL-BRASIL": "#4a3aa7", "SP2010": "#e34948", "Essay-BR": "#8b8a86"}

INDICE = {}  # pasta -> descrição, vira o LEIAME.md


# ============================== utilitários ==============================

def estilo(ax, grade_y=True, grade_x=False):
    ax.set_facecolor(SUPERFICIE)
    ax.grid(False)
    if grade_y:
        ax.yaxis.grid(True, color=GRADE, linewidth=0.8)
    if grade_x:
        ax.xaxis.grid(True, color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRADE)
    ax.tick_params(colors=TEXTO2, labelsize=9)


def titulo(ax, texto, pad=6):
    ax.set_title(texto, loc="left", color=TEXTO, fontsize=11, pad=pad)


def rotulos(ax, x=None, y=None):
    if x:
        ax.set_xlabel(x, color=TEXTO2, fontsize=9)
    if y:
        ax.set_ylabel(y, color=TEXTO2, fontsize=9)


def salvar(fig, pasta: str, nome: str):
    d = PLOTS / pasta
    d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(d / f"{nome}.png", dpi=160, facecolor=SUPERFICIE)
    plt.close(fig)
    print(f"  🖼️  {d / nome}.png")


def legenda(ax, **kw):
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXTO, **kw)


def legenda_topo(ax):
    """Legenda centralizada na folga acima das barras (não cobre dado)."""
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXTO, loc="upper center", ncols=2)


def barras(ax, categorias, series: dict, ylim=(0, 1.22), fmt="{:.2f}", rotulo_valores=True):
    """Barras agrupadas. series = {nome: (valores, cor)}. Rótulo de valor em cima de cada barra."""
    n = len(series)
    x = np.arange(len(categorias))
    largura = 0.8 / n
    for i, (nome, (valores, cor)) in enumerate(series.items()):
        pos = x - 0.4 + largura * (i + 0.5)
        ax.bar(pos, valores, width=largura * 0.92, color=cor, label=nome, edgecolor=SUPERFICIE, linewidth=1)
        if rotulo_valores:
            for px, v in zip(pos, valores):
                if not np.isnan(v):
                    ax.text(px, v + (ylim[1] - ylim[0]) * 0.01, fmt.format(v), ha="center", va="bottom",
                            fontsize=7 if n > 2 else 8, color=TEXTO2)
    ax.set_xticks(x, categorias)
    ax.set_ylim(*ylim)
    if ylim[1] > 1:  # folga acima de 1.0 é só p/ rótulos e legenda — eixo vai até 1.0
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.spines["left"].set_bounds(0, 1)
    estilo(ax)


def heatmap(ax, matriz, linhas, colunas, fmt="{:.2f}", vmin=0, vmax=1, destaque_diagonal=None):
    matriz = np.asarray(matriz, dtype=float)
    ax.imshow(matriz, cmap=SEQ_AZUL, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            v = matriz[i, j]
            if np.isnan(v):
                continue
            claro = (v - vmin) / (vmax - vmin) > 0.55
            peso = "bold" if destaque_diagonal and destaque_diagonal(i, j) else "normal"
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="#ffffff" if claro else TEXTO, fontweight=peso)
    ax.set_xticks(range(len(colunas)), colunas)
    ax.set_yticks(range(len(linhas)), linhas)
    ax.tick_params(colors=TEXTO2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if destaque_diagonal:
        for i in range(matriz.shape[0]):
            for j in range(matriz.shape[1]):
                if destaque_diagonal(i, j):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=LARANJA, linewidth=2))


def matriz_confusao(ax, cm, titulo_txt):
    cm = np.asarray(cm, dtype=float)
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap=SEQ_AZUL, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(cm[i, j]):,}\n({pct[i, j]:.1%})".replace(",", "."), ha="center", va="center",
                    fontsize=9, color="#ffffff" if pct[i, j] > 0.55 else TEXTO)
    ax.set_xticks([0, 1], ["maior", "menor"])
    ax.set_yticks([0, 1], ["maior", "menor"])
    ax.tick_params(colors=TEXTO2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    rotulos(ax, "Previsto", "Real")
    titulo(ax, titulo_txt)


# ============================== leitura dos .txt ==============================

def ler_blocos(path: Path) -> list:
    """Divide um relatório em blocos '=== TÍTULO ===' e extrai os números de cada um."""
    texto = path.read_text(encoding="utf-8")
    partes = re.split(r"^\s*=== (.+?) ===\s*$", texto, flags=re.M)
    blocos = []
    for tit, corpo in zip(partes[1::2], partes[2::2]):
        b = {"titulo": tit.strip(), "fontes": {}, "extras": {}}
        m = re.search(r"Acurácia: ([\d.]+)\s*\|\s*F1 macro: ([\d.]+)", corpo)
        if m:
            b["acc"], b["f1"] = float(m.group(1)), float(m.group(2))
        for nome, v in re.findall(r"^\s{4}(\S.*?)\s*: recall ([\d.]+)\s+\(n=", corpo, flags=re.M):
            b["fontes"][nome.strip()] = float(v)
        for nome, v in re.findall(r"↳ (.+?) \(n=\d+\): recall ([\d.]+)", corpo):
            b["extras"][nome.strip()] = float(v)
        for nome, v in re.findall(r"^\s+(Acurácia|F1 macro|Recall menor|Recall maior|ROC-AUC)[^:\n]*:\s*([\d.]+)",
                                  corpo, flags=re.M):
            b["extras"].setdefault(nome, float(v))
        m = re.search(r"^F1 \(macro\)\s*:\s*([\d.]+)", corpo, flags=re.M)  # formato dos relatórios de modelo
        if m:
            b["extras"].setdefault("F1 macro", float(m.group(1)))
        m = re.search(r"\[\[\s*(\d+)\s+(\d+)\]\s*\[\s*(\d+)\s+(\d+)\]\]", corpo)
        if m:
            a, b_, c, d = map(int, m.groups())
            b["cm"] = [[a, b_], [c, d]]
        blocos.append(b)
    return blocos


def ler_subblocos(path: Path) -> list:
    """Para experimentos que usam '--- título ---' (b2w/dg idade real)."""
    texto = path.read_text(encoding="utf-8")
    partes = re.split(r"^--- (.+?) ---\s*$", texto, flags=re.M)
    saida = []
    for tit, corpo in zip(partes[1::2], partes[2::2]):
        met = {}
        for nome, v in re.findall(r"^\s+(Acurácia|F1 macro|Recall menor|Recall maior|ROC-AUC)[^:\n]*:\s*([\d.]+)",
                                  corpo, flags=re.M):
            met.setdefault(nome, float(v))
        saida.append((tit.strip(), met))
    return saida


def ler_top(path: Path, cabecalho: str) -> pd.Series:
    texto = path.read_text(encoding="utf-8")
    i = texto.find(cabecalho)
    if i < 0:
        return pd.Series(dtype=float)
    itens = {}
    for linha in texto[i:].splitlines()[1:]:
        m = re.match(r"^\s+(\w+)\s*:\s*([+-]?[\d.]+)\s*$", linha)
        if m:
            itens[m.group(1)] = float(m.group(2))
        elif itens and not linha.strip():
            break
    return pd.Series(itens)


def existe(*paths) -> bool:
    faltando = [p for p in paths if not Path(p).exists()]
    for p in faltando:
        print(f"  ⚠️  pulando: {p} não existe")
    return not faltando


# ============================== gráficos por experimento ==============================

def baseline_tfidf_nb():
    p = RES / "tfidf_naive_bayes/baseline_relatorio.txt"
    if not existe(p):
        return
    blocos = {b["titulo"]: b for b in ler_blocos(p)}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, nome in zip(axes, ["VALIDAÇÃO", "TESTE"]):
        matriz_confusao(ax, blocos[nome]["cm"], f"{nome.capitalize()}: acurácia {blocos[nome]['extras']['Acurácia']:.3f}")
    salvar(fig, "baseline_tfidf_nb", "matriz_confusao")

    p2 = RES / "tfidf_naive_bayes/ablacao_leave_one_source_out.txt"
    if existe(p2):
        ctrl = ler_blocos(p2)[0]["fontes"]
        fig, ax = plt.subplots(figsize=(8, 4))
        barras(ax, [CURTO[f] for f in FONTES], {"Acerto": ([ctrl[f] for f in FONTES], AZUL)})
        ax.get_legend() and ax.get_legend().remove()
        rotulos(ax, y="Acerto na fonte (validação)")
        titulo(ax, "TF-IDF + Naive Bayes: acerto por fonte (todas no treino)")
        salvar(fig, "baseline_tfidf_nb", "acerto_por_fonte")
    INDICE["baseline_tfidf_nb"] = "Baseline TF-IDF + Naive Bayes: matriz de confusão (val/teste) e acerto por fonte."


def _loso_heatmap(p: Path, pasta: str, nome_modelo: str):
    blocos = ler_blocos(p)
    ctrl = next(b for b in blocos if b["titulo"].startswith("CONTROLE"))
    linhas, matriz = ["nenhuma (controle)"], [[ctrl["fontes"].get(f, np.nan) for f in FONTES]]
    excl = []
    for f in FONTES:
        b = next((b for b in blocos if b["titulo"] == f"SEM '{f}' NO TREINO"), None)
        if b:
            linhas.append(CURTO[f])
            matriz.append([b["fontes"].get(g, np.nan) for g in FONTES])
            excl.append((f, ctrl["fontes"][f], b["fontes"][f]))

    fig, ax = plt.subplots(figsize=(8.5, 5))
    heatmap(ax, matriz, linhas, [CURTO[f] for f in FONTES],
            destaque_diagonal=lambda i, j: i > 0 and FONTES[j] == excl[i - 1][0])
    rotulos(ax, "Fonte avaliada (validação)", "Fonte excluída do treino")
    titulo(ax, f"{nome_modelo}: leave-one-source-out (acerto por fonte)")
    salvar(fig, pasta, "heatmap_acerto_por_fonte")

    fig, ax = plt.subplots(figsize=(8, 4))
    barras(ax, [CURTO[f] for f, _, _ in excl],
           {"Fonte no treino": ([c for _, c, _ in excl], AZUL), "Fonte fora do treino": ([e for _, _, e in excl], LARANJA)})
    legenda_topo(ax)
    rotulos(ax, y="Acerto na fonte (validação)")
    titulo(ax, f"{nome_modelo}: acerto da fonte quando ela sai do treino")
    salvar(fig, pasta, "queda_fonte_excluida")


def loso_tfidf_nb():
    p = RES / "tfidf_naive_bayes/ablacao_leave_one_source_out.txt"
    if existe(p):
        _loso_heatmap(p, "loso_tfidf_nb", "TF-IDF + Naive Bayes")
        INDICE["loso_tfidf_nb"] = ("Leave-one-source-out do baseline: heatmap (linha = fonte excluída, "
                                   "coluna = fonte avaliada; contorno = a fonte que saiu) e queda da fonte excluída.")


def loso_atributos_rf():
    p = RES / "atributos_linguisticos/ablacao_leave_one_source_out.txt"
    if existe(p):
        _loso_heatmap(p, "loso_atributos_rf", "Atributos linguísticos + Random Forest")
        INDICE["loso_atributos_rf"] = "Mesmo leave-one-source-out, com Random Forest nos 39 atributos linguísticos."


def atributos_classificadores():
    p = RES / "atributos_linguisticos/classificadores_relatorio.txt"
    if not existe(p):
        return
    blocos = {b["titulo"]: b for b in ler_blocos(p)}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (chave, nome) in zip(axes, [("LOGREG — VALIDAÇÃO", "Regressão Logística"),
                                        ("RANDOM FOREST — VALIDAÇÃO", "Random Forest")]):
        matriz_confusao(ax, blocos[chave]["cm"], f"{nome}: acurácia {blocos[chave]['extras']['Acurácia']:.3f}")
    salvar(fig, "atributos_classificadores", "matriz_confusao_validacao")

    coef = ler_top(p, "Top 10 atributos por peso")
    imp = ler_top(p, "Top 10 atributos por importância")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    c = coef.iloc[::-1]
    axes[0].barh(c.index, c.values, color=[LARANJA if v > 0 else AZUL for v in c.values], height=0.7)
    axes[0].axvline(0, color=TEXTO2, linewidth=0.8)
    estilo(axes[0], grade_y=False, grade_x=True)
    rotulos(axes[0], "Coeficiente (laranja = puxa p/ menor, azul = puxa p/ maior)")
    titulo(axes[0], "Regressão Logística: top 10 coeficientes")
    i = imp.iloc[::-1]
    axes[1].barh(i.index, i.values, color=AMARELO, height=0.7)
    estilo(axes[1], grade_y=False, grade_x=True)
    rotulos(axes[1], "Importância (redução de impureza)")
    titulo(axes[1], "Random Forest: top 10 importâncias")
    salvar(fig, "atributos_classificadores", "atributos_mais_importantes")
    INDICE["atributos_classificadores"] = ("Regressão Logística e Random Forest nos atributos linguísticos: "
                                           "matrizes de confusão e atributos mais importantes.")


def comparacao_algoritmos_tfidf():
    p = RES / "tfidf_algoritmos/comparacao_algoritmos.csv"
    if not existe(p):
        return
    df = pd.read_csv(p, index_col=0)
    algos = list(df.index)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    barras(ax, algos, {"F1 macro (todas as fontes no treino)": (df["f1_val"].values, AZUL),
                       "Acerto na fonte excluída (LOSO, média)": (df["loso_media"].values, LARANJA)})
    legenda_topo(ax)
    rotulos(ax, y="Métrica (validação)")
    titulo(ax, "Algoritmos sobre TF-IDF: desempenho vs. generalização p/ fonte nova")
    salvar(fig, "comparacao_algoritmos_tfidf", "f1_vs_loso")

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    heatmap(ax, df[[f"loso_{f}" for f in FONTES]].values, algos, [CURTO[f] for f in FONTES])
    rotulos(ax, "Fonte excluída do treino (e avaliada)")
    titulo(ax, "Acerto na fonte excluída, por algoritmo")
    salvar(fig, "comparacao_algoritmos_tfidf", "loso_por_fonte")
    INDICE["comparacao_algoritmos_tfidf"] = ("NB, Regressão Logística, SVM e Random Forest no mesmo TF-IDF: "
                                             "F1 geral vs. acerto em fonte nunca vista (LOSO), e LOSO por fonte.")


def curvas_aprendizado():
    p = RES / "curvas_aprendizado/curvas_aprendizado.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    for features, nome_feat in [("tfidf", "TF-IDF"), ("atributos", "atributos linguísticos")]:
        d = df[df["features"] == features]
        algos = list(dict.fromkeys(d["algoritmo"]))

        # uma figura por métrica: small multiples, um painel por algoritmo (treino vs validação)
        for metrica, rotulo_y, ylim in [("acc", "Acurácia", (0.5, 1.02)), ("logloss", "Log-loss (menor = melhor)", None)]:
            com_valor = [a for a in algos if d[d["algoritmo"] == a][f"{metrica}_val"].notna().any()]
            if not com_valor:
                continue
            fig, axes = plt.subplots(1, len(com_valor), figsize=(3.6 * len(com_valor), 3.8), sharey=True, squeeze=False)
            for ax, a in zip(axes[0], com_valor):
                da = d[d["algoritmo"] == a]
                ax.plot(da["n_treino"], da[f"{metrica}_treino"], color=AZUL, linewidth=2, marker="o", markersize=5, label="Treino")
                ax.plot(da["n_treino"], da[f"{metrica}_val"], color=LARANJA, linewidth=2, marker="o", markersize=5, label="Validação")
                ax.set_xscale("log")
                estilo(ax, grade_x=True)
                if ylim:
                    ax.set_ylim(*ylim)
                titulo(ax, a)
                rotulos(ax, "Nº de textos de treino (log)")
            rotulos(axes[0][0], y=rotulo_y)
            legenda(axes[0][0], loc="best")
            fig.suptitle(f"Curva de aprendizado: {nome_feat}", x=0.01, ha="left", color=TEXTO, fontsize=12)
            salvar(fig, "curvas_aprendizado", f"{features}_{metrica}")

        # todos os algoritmos juntos, só validação
        fig, ax = plt.subplots(figsize=(7, 4))
        for a in algos:
            da = d[d["algoritmo"] == a]
            ax.plot(da["n_treino"], da["acc_val"], color=COR_ALGORITMO[a], linewidth=2, marker="o", markersize=5, label=a)
        ax.set_xscale("log")
        estilo(ax, grade_x=True)
        rotulos(ax, "Nº de textos de treino (log)", "Acurácia na validação")
        legenda(ax, loc="lower right")
        titulo(ax, f"Acurácia na validação x tamanho do treino: {nome_feat}")
        salvar(fig, "curvas_aprendizado", f"{features}_comparacao_validacao")
    INDICE["curvas_aprendizado"] = ("Equivalente a 'train loss' para modelos que não treinam por épocas: acurácia e "
                                    "log-loss de treino vs. validação com treino crescente (2% a 100%). Distância "
                                    "grande treino-validação = modelo decorando. SVM não tem log-loss (sem probabilidade).")


def varredura_max_features():
    p = RES / "tfidf_naive_bayes/varredura_max_features.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    x = df["vocab"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        estilo(ax, grade_x=True)
        ax.axvline(50_000, color=TEXTO2, linestyle=":", linewidth=1)
        rotulos(ax, "Tamanho do vocabulário (nº de features, escala log)")
    ax1.plot(x, df["f1_val"], color=AZUL, linewidth=2, marker="o", markersize=6)
    ax1.plot(x, df["loso_media"], color=LARANJA, linewidth=2, marker="o", markersize=6)
    ax1.set_ylim(0, 1)
    rotulos(ax1, y="Métrica")
    titulo(ax1, "Desempenho x tamanho do vocabulário")
    ax1.annotate("F1 macro (validação)", (x[-1], df["f1_val"].iloc[-1]), xytext=(-4, 8),
                 textcoords="offset points", ha="right", color=TEXTO, fontsize=9)
    ax1.annotate("Acerto na fonte excluída (LOSO, média)", (x[-1], df["loso_media"].iloc[-1]),
                 xytext=(-4, -16), textcoords="offset points", ha="right", color=TEXTO, fontsize=9)
    ax1.text(50_000, 0.02, " 50k (atual)", color=TEXTO2, fontsize=8)
    ax2.plot(x, df["cobertura"] * 100, color=AZUL, linewidth=2, marker="o", markersize=6)
    ax2.set_ylim(0, 100)
    rotulos(ax2, y="% das ocorrências de termos cobertas")
    titulo(ax2, f"Cobertura do corpus (vocabulário total: {int(x[-1]):,})".replace(",", "."))
    i50 = int(np.flatnonzero(df["max_features"].astype(str) == "50000")[0])
    ax2.annotate(f"{df['cobertura'].iloc[i50]:.1%}".replace(".", ","), (x[i50], df["cobertura"].iloc[i50] * 100),
                 xytext=(-6, 8), textcoords="offset points", ha="right", color=TEXTO, fontsize=9)
    salvar(fig, "varredura_max_features", "desempenho_e_cobertura")

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    heatmap(ax, df[[f"loso_{f}" for f in FONTES]].values, df["max_features"].astype(str).tolist(), [CURTO[f] for f in FONTES])
    rotulos(ax, "Fonte excluída do treino (e avaliada)", "max_features")
    titulo(ax, "Acerto na fonte excluída, por tamanho de vocabulário")
    salvar(fig, "varredura_max_features", "loso_por_fonte")
    INDICE["varredura_max_features"] = ("Por que 50.000 features: F1, LOSO e cobertura do corpus para "
                                        "vocabulários de 500 até sem teto.")


def remover_termos_de_fonte():
    arquivos = {"Naive Bayes": RES / "tfidf_naive_bayes/remover_termos_de_fonte.csv",
                "Regressão Logística": RES / "tfidf_algoritmos/remover_termos_de_fonte_lr.csv",
                "SVM linear": RES / "tfidf_algoritmos/remover_termos_de_fonte_svm.csv"}
    dados = {a: pd.read_csv(p) for a, p in arquivos.items() if existe(p)}
    if not dados:
        return
    series = [("f1_idade", "F1 idade", AZUL), ("detect_fonte", "Detectabilidade da fonte", LARANJA),
              ("loso_media", "Acerto na fonte excluída (LOSO)", AQUA)]
    slug = {"Naive Bayes": "nb", "Regressão Logística": "lr", "SVM linear": "svm"}
    for algo, df in dados.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, v in zip(axes, ["intra-classe", "geral"]):
            d = df[df["variante"] == v]
            for col, nome, cor in series:
                ax.plot(d["pct_removido"], d[col], color=cor, linewidth=2, marker="o", markersize=6, label=nome)
            n_f = sum(c.startswith("loso_") and c != "loso_media" for c in df.columns)
            ax.axhline(1 / n_f, color=TEXTO2, linestyle=":", linewidth=1)
            ax.text(25, 1 / n_f - 0.04, f"acaso p/ prever a fonte (1/{n_f})", color=TEXTO2, fontsize=8)
            ax.set_ylim(0, 1)
            estilo(ax, grade_x=True)
            titulo(ax, f"{algo}: ranking {v}")
            rotulos(ax, "% dos termos removidos (mais associados à fonte primeiro)")
        rotulos(axes[0], y="Métrica")
        legenda(axes[0], loc="upper right")
        salvar(fig, "remover_termos_de_fonte", f"curvas_{slug[algo]}")

    # comparação entre algoritmos (ranking intra-classe), uma métrica por painel
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (col, nome, _) in zip(axes, series):
        for algo, df in dados.items():
            d = df[df["variante"] == "intra-classe"]
            ax.plot(d["pct_removido"], d[col], color=COR_ALGORITMO[algo], linewidth=2, marker="o", markersize=5, label=algo)
        ax.set_ylim(0, 1)
        estilo(ax, grade_x=True)
        titulo(ax, nome)
        rotulos(ax, "% dos termos removidos")
    rotulos(axes[0], y="Métrica (validação)")
    legenda(axes[0], loc="lower left")
    fig.suptitle("Remoção de termos de fonte (ranking intra-classe): comparação entre algoritmos",
                 x=0.01, ha="left", color=TEXTO, fontsize=12)
    salvar(fig, "remover_termos_de_fonte", "comparacao_algoritmos")
    INDICE["remover_termos_de_fonte"] = ("Tratamento para a fonte ficar menos detectável: remove progressivamente os "
                                         "termos mais associados à fonte (chi²). Uma figura por algoritmo e uma comparando os três.")


def vocab_compartilhado():
    p = RES / "tfidf_naive_bayes/controle_vocab_compartilhado.txt"
    if existe(p):
        blocos = ler_blocos(p)
        orig = next(b for b in blocos if b["titulo"].startswith("ORIGINAL"))
        ctrl = next(b for b in blocos if b["titulo"].startswith("CONTROLE"))
        fig, ax = plt.subplots(figsize=(9, 4.2))
        barras(ax, ["Geral"] + [CURTO[f] for f in FONTES],
               {f"Vocabulário livre": ([orig["acc"]] + [orig["fontes"][f] for f in FONTES], AZUL),
                f"Só termos em ≥2 fontes": ([ctrl["acc"]] + [ctrl["fontes"][f] for f in FONTES], LARANJA)})
        legenda_topo(ax)
        rotulos(ax, y="Acerto (validação)")
        titulo(ax, "Vocabulário restrito a termos compartilhados: todas as fontes no treino")
        salvar(fig, "vocab_compartilhado", "controle")
    p = RES / "tfidf_naive_bayes/ablacao_leave_one_source_out_vocab_compartilhado.txt"
    if existe(p):
        blocos = ler_blocos(p)
        livre, restrito = [], []
        for f in FONTES:
            bl = next((b for b in blocos if b["titulo"].startswith(f"SEM '{f}'") and "LIVRE" in b["titulo"]), None)
            br = next((b for b in blocos if b["titulo"].startswith(f"SEM '{f}'") and "restrito" in b["titulo"]), None)
            livre.append(bl["fontes"][f] if bl else np.nan)
            restrito.append(br["fontes"][f] if br else np.nan)
        fig, ax = plt.subplots(figsize=(8, 4))
        barras(ax, [CURTO[f] for f in FONTES], {"Vocabulário livre": (livre, AZUL), "Só termos em ≥2 fontes": (restrito, LARANJA)})
        legenda_topo(ax)
        rotulos(ax, "Fonte excluída do treino", "Acerto na fonte excluída")
        titulo(ax, "Leave-one-source-out: vocabulário livre vs. compartilhado")
        salvar(fig, "vocab_compartilhado", "loso")
    INDICE["vocab_compartilhado"] = "Controle com vocabulário só de termos presentes em ≥2 fontes (geral e leave-one-source-out)."


def ordem_palavras_embaralhada():
    p = RES / "tfidf_naive_bayes/controle_ordem_palavras_embaralhada.txt"
    if not existe(p):
        return
    blocos = ler_blocos(p)
    orig = next(b for b in blocos if b["titulo"].startswith("ORIGINAL"))
    emb = next(b for b in blocos if b["titulo"].startswith("EMBARALHADO"))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    barras(ax, ["Geral"] + [CURTO[f] for f in FONTES],
           {"Ordem original": ([orig["acc"]] + [orig["fontes"][f] for f in FONTES], AZUL),
            "Ordem embaralhada": ([emb["acc"]] + [emb["fontes"][f] for f in FONTES], LARANJA)})
    legenda_topo(ax)
    rotulos(ax, y="Acerto (validação)")
    titulo(ax, "Ordem das palavras embaralhada: TF-IDF + Naive Bayes")
    salvar(fig, "ordem_palavras_embaralhada", "acerto_por_fonte")
    INDICE["ordem_palavras_embaralhada"] = "Controle: mesmo texto com as palavras embaralhadas (o sinal vem de quais palavras, não da ordem)."


def _idade_real(p: Path, pasta: str, nome: str):
    sub = ler_subblocos(p)
    if len(sub) < 2:
        print(f"  ⚠️  formato inesperado em {p}")
        return
    metricas = ["Acurácia", "F1 macro", "Recall menor", "Recall maior", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    barras(ax, metricas, {"Treino na distribuição natural": ([sub[0][1].get(m, np.nan) for m in metricas], AZUL),
                          "Treino balanceado": ([sub[1][1].get(m, np.nan) for m in metricas], LARANJA)})
    ax.axhline(0.5, color=TEXTO2, linestyle=":", linewidth=1)
    legenda_topo(ax)
    rotulos(ax, y="Métrica (validação)")
    titulo(ax, f"{nome}: idade real dentro de uma única fonte")
    salvar(fig, pasta, "metricas")


def idade_real_dentro_da_fonte():
    p = RES / "tfidf_naive_bayes/experimento_b2w_idade_real.txt"
    if existe(p):
        _idade_real(p, "b2w_idade_real", "B2W-Reviews")
        INDICE["b2w_idade_real"] = "Só B2W-Reviews (idade real, mesmo gênero textual): natural vs. balanceado. Linha pontilhada = acaso (0,5) para F1/AUC."
    p = RES / "tfidf_naive_bayes/experimento_dg_idade_real.txt"
    if existe(p):
        _idade_real(p, "dg_idade_real", "Discurso & Gramática")
        INDICE["dg_idade_real"] = "Só Discurso & Gramática (idade real, mesmo gênero textual): natural vs. balanceado."


def fala_informal():
    p = RES / "tfidf_naive_bayes/experimento_fala_informal.txt"
    if not existe(p):
        return
    blocos = [b for b in ler_blocos(p) if b["fontes"]]
    nomes = {0: "Só C-ORAL\n(desbalanceado)", 1: "Só C-ORAL\n(balanceado)", 2: "CHILDES + C-ORAL"}
    cats = [nomes.get(i, b["titulo"][:25]) for i, b in enumerate(blocos)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    barras(ax, cats, {"CHILDES-PT": ([b["fontes"].get("CHILDES-PT", np.nan) for b in blocos], AZUL),
                      "C-ORAL-BRASIL": ([b["fontes"].get("C-ORAL-BRASIL", np.nan) for b in blocos], LARANJA)})
    ax.axhline(0.5, color=TEXTO2, linestyle=":", linewidth=1)
    legenda_topo(ax)
    rotulos(ax, "Com o que o modelo foi treinado", "Acerto na fonte (validação)")
    titulo(ax, "Só fala espontânea: CHILDES-PT (crianças) vs. C-ORAL-BRASIL (adultos)")
    salvar(fig, "fala_informal", "acerto_por_cenario")
    INDICE["fala_informal"] = "Isolamento de modalidade (só fala): generaliza de fala adulta para fala infantil?"


def peso_b2w_menor():
    p = RES / "tfidf_naive_bayes/teste_peso_b2w_menor.txt"
    if not existe(p):
        return
    blocos = [b for b in ler_blocos(p) if b["titulo"].startswith("Peso")]
    pesos = [int(re.match(r"Peso (\d+)x", b["titulo"]).group(1)) for b in blocos]
    fig, ax = plt.subplots(figsize=(7, 4))
    for chave, nome, cor in [(None, "Acurácia geral", AZUL), ("B2W menor", "Recall B2W menor", LARANJA),
                             ("B2W maior", "Recall B2W maior", AQUA)]:
        ys = [b["acc"] if chave is None else b["extras"].get(chave, np.nan) for b in blocos]
        ax.plot(pesos, ys, color=cor, linewidth=2, marker="o", markersize=6, label=nome)
    ax.set_xscale("log")
    ax.set_xticks(pesos, [f"{w}x" for w in pesos])
    ax.set_ylim(0, 1.05)
    estilo(ax, grade_x=True)
    legenda(ax, loc="center right")
    rotulos(ax, "Peso dado aos menores reais do B2W no treino", "Métrica (validação)")
    titulo(ax, "Mais peso aos menores reais do B2W")
    salvar(fig, "peso_b2w_menor", "metricas_por_peso")
    INDICE["peso_b2w_menor"] = "Sample weight maior para os poucos menores reais do B2W: troca erro por erro?"


def stopwords():
    p = RES / "tfidf_stopwords/stopwords.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    nomes = {"original": "Original", "sem_stopwords": "Sem stopwords",
             "sem_stop_maxdf": "Sem stopwords\n+ sem frequentes", "so_stopwords": "Só stopwords"}
    variantes = [v for v in nomes if v in set(df["variante"])]
    algos = list(dict.fromkeys(df["algoritmo"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (col, tit) in zip(axes, [("f1_val", "F1 macro (todas as fontes no treino)"),
                                     ("loso_media", "Acerto na fonte excluída (LOSO, média)")]):
        series = {a: ([df[(df["variante"] == v) & (df["algoritmo"] == a)][col].iloc[0] for v in variantes],
                      COR_ALGORITMO[a]) for a in algos}
        barras(ax, [nomes[v] for v in variantes], series)
        titulo(ax, tit)
    rotulos(axes[0], y="Métrica (validação)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXTO, loc="upper center", ncols=4)
    salvar(fig, "stopwords", "f1_e_loso")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    d = df[df["algoritmo"] == "Naive Bayes"].set_index("variante").reindex(variantes)
    heatmap(ax, d[[f"loso_{f}" for f in FONTES]].values, [nomes[v].replace("\n", " ") for v in variantes],
            [CURTO[f] for f in FONTES])
    rotulos(ax, "Fonte excluída do treino (e avaliada)")
    titulo(ax, "Naive Bayes: acerto na fonte excluída por variante")
    salvar(fig, "stopwords", "loso_por_fonte_nb")
    INDICE["stopwords"] = ("Remoção de stopwords (NLTK ∪ spaCy) antes do TF-IDF: original, sem stopwords, sem "
                           "stopwords + sem termos frequentes, e só stopwords. F1 e LOSO por algoritmo.")


def sem_essay_br():
    p = RES / "sem_essay_br/sem_essay_br.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    nomes = {"com_essay": "Com Essay-BR", "sem_essay_corte_b2w": "Sem Essay-BR\n(corte no B2W)",
             "com_essay_balanceado": "Com Essay-BR\n(rebalanceado)",
             "sem_essay": "Sem Essay-BR", "sem_essay_balanceado": "Sem Essay-BR\n(rebalanceado)"}
    variantes = [v for v in nomes if v in set(df["variante"])]
    algos = list(dict.fromkeys(df["algoritmo"]))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, (col, tit) in zip(axes, [("f1_val_sem_essay", "F1 macro (validação sem Essay-BR)"),
                                     ("loso_media", "Acerto na fonte excluída (LOSO, média das outras fontes)")]):
        series = {a: ([df[(df["variante"] == v) & (df["algoritmo"] == a)][col].iloc[0] for v in variantes],
                      COR_ALGORITMO[a]) for a in algos}
        barras(ax, [nomes[v] for v in variantes], series)
        titulo(ax, tit)
    rotulos(axes[0], y="Métrica (validação)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXTO, loc="upper center", ncols=4)
    salvar(fig, "sem_essay_br", "f1_e_loso")

    fontes = [f for f in FONTES if f"loso_{f}" in df.columns]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, a in zip(axes, ["Naive Bayes", "SVM linear"]):
        d = df[df["algoritmo"] == a].set_index("variante").reindex(variantes)
        heatmap(ax, d[[f"loso_{f}" for f in fontes]].values, [nomes[v].replace("\n", " ") for v in variantes],
                [CURTO[f] for f in fontes])
        titulo(ax, f"{a}: acerto na fonte excluída")
    salvar(fig, "sem_essay_br", "loso_por_fonte")
    INDICE["sem_essay_br"] = ("Efeito de tirar o Essay-BR (rótulo presumido) do treino no LOSO das outras fontes, "
                              "com e sem rebalancear as classes.")


def reducao_essay_br():
    p = RES / "sem_essay_br/reducao_essay_br.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    algos = list(dict.fromkeys(df["algoritmo"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for a in algos:
        d = df[df["algoritmo"] == a].sort_values("n_essay")
        ax1.plot(d["n_essay"], d["loso_media"], color=COR_ALGORITMO[a], linewidth=2, marker="o", markersize=6, label=a)
    ax1.set_ylim(0, 1)
    estilo(ax1, grade_x=True)
    rotulos(ax1, "Textos do Essay-BR mantidos no treino", "Acerto na fonte excluída (LOSO, média das outras fontes)")
    titulo(ax1, "LOSO médio por quantidade de Essay-BR")
    legenda(ax1, loc="upper right")

    cores_fonte = {f: COR_FONTE[f] for f in FONTES if f"loso_{f}" in df.columns}
    d = df[df["algoritmo"] == "SVM linear"].sort_values("n_essay")
    for f, cor in cores_fonte.items():
        ax2.plot(d["n_essay"], d[f"loso_{f}"], color=cor, linewidth=2, marker="o", markersize=5)
    # rótulos no fim de cada linha, afastados verticalmente para não se sobreporem (mín. 0,04)
    ys = sorted((d[f"loso_{f}"].iloc[-1], f) for f in cores_fonte)
    pos = []
    for y, _ in ys:
        pos.append(max(y, pos[-1] + 0.04) if pos else y)
    for (y, f), y_rot in zip(ys, pos):
        ax2.annotate(CURTO[f], (d["n_essay"].iloc[-1], y), xytext=(d["n_essay"].iloc[-1] * 1.03, y_rot),
                     textcoords="data", va="center", fontsize=8, color=TEXTO,
                     arrowprops=dict(arrowstyle="-", color=GRADE, linewidth=0.8) if abs(y_rot - y) > 0.01 else None)
    ax2.set_xlim(right=d["n_essay"].max() * 1.18)
    estilo(ax2, grade_x=True)
    rotulos(ax2, "Textos do Essay-BR mantidos no treino")
    titulo(ax2, "SVM linear: acerto em cada fonte fora do treino")
    salvar(fig, "sem_essay_br", "reducao_essay_br")
    INDICE["sem_essay_br"] = INDICE.get("sem_essay_br", "") + (" Redução gradual do Essay-BR (0 a todos os textos), "
                                                               "balanceando com corte no B2W.")


def transformers():
    # Fonte do histórico: outputs/results/transformer_<modelo>/historico_treino[_smoke].json (gravado pelo
    # script de treino desde 27/09/2026) ou, se não existir, o trainer_state do checkpoint de maior passo
    # (que só vai até a melhor época, porque só o melhor checkpoint é guardado).
    runs = {}
    for s in sorted(Path("outputs/checkpoints").glob("*/checkpoint-*/trainer_state.json")):
        run, passo = s.parent.parent.name, int(s.parent.name.split("-")[-1])
        if run not in runs or passo > runs[run][0]:
            runs[run] = (passo, s)
    runs = {r: (s, json.loads(s.read_text())["log_history"]) for r, (_, s) in runs.items()}
    for s in sorted(RES.glob("transformer_*/historico_treino*.json")):
        run = s.parent.name.removeprefix("transformer_") + ("_smoke" if "smoke" in s.stem else "")
        runs[run] = (s, json.loads(s.read_text()))
    if not runs:
        print("  ⚠️  pulando transformer: nenhum histórico de treino")
        return
    for run, (s, hist) in runs.items():
        # o transformers 5.x registra o loss de treino somado nos passos de acumulação de gradiente
        # (1º valor ≈ 0,69 × grad_accum); divide para ficar na mesma escala do loss de validação
        rel = s.parents[2] / "results" / f"transformer_{run.removesuffix('_smoke')}" if "checkpoints" in s.parts \
            else s.parent
        rel = rel / f"relatorio{'_smoke' if 'smoke' in run else ''}.txt"
        m = re.search(r"grad_accum=(\d+)", rel.read_text(encoding="utf-8")) if rel.exists() else None
        accum = int(m.group(1)) if m else 1
        tr = [(h["step"], h["loss"] / accum) for h in hist if "loss" in h]
        ev = [(h["step"], h["eval_loss"], h.get("eval_accuracy"), h.get("eval_f1_macro")) for h in hist if "eval_loss" in h]
        pasta = f"transformer_{run}"
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
        if len(tr) > 50:  # treino completo: linha fina + média móvel de 20 registros (200 passos)
            passos, perdas = zip(*tr)
            ax1.plot(passos, perdas, color=AZUL, linewidth=0.8, alpha=0.35)
            ax1.plot(passos, pd.Series(perdas).rolling(20, min_periods=1).mean(), color=AZUL, linewidth=2,
                     label="Loss de treino (média móvel)")
        elif tr:
            ax1.plot(*zip(*tr), color=AZUL, linewidth=2, marker="o", markersize=5, label="Loss de treino")
        if ev:
            ax1.plot([e[0] for e in ev], [e[1] for e in ev], color=LARANJA, linewidth=2, marker="o", markersize=7, label="Loss de validação")
            ax2.plot([e[0] for e in ev], [e[2] for e in ev], color=AZUL, linewidth=2, marker="s", markersize=10, label="Acurácia")
            ax2.plot([e[0] for e in ev], [e[3] for e in ev], color=LARANJA, linewidth=2, marker="o", markersize=7, label="F1 macro")
            for e in ev:
                ax2.annotate(f"{e[3]:.3f}", (e[0], e[3]), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color=TEXTO2)
        for ax in (ax1, ax2):
            estilo(ax, grade_x=True)
            rotulos(ax, "Passo de treino")
            legenda(ax, loc="best")
        ax2.set_ylim(0.5, 1.0)
        rotulos(ax1, y="Loss (entropia cruzada)")
        rotulos(ax2, y="Métrica (validação)")
        aviso = " (smoke test, poucos pontos)" if "smoke" in run else ""
        titulo(ax1, f"{run}: loss{aviso}")
        titulo(ax2, "Validação ao fim de cada época")
        salvar(fig, pasta, "loss_e_metricas")
        INDICE[pasta] = (f"Transformer ({run}): loss de treino por passo (dividido por grad_accum={accum}), loss e "
                         f"métricas de validação por época (lido de {s}).")


def transformer_teste_e_loso():
    """BERTimbau (texto original e normalizado) x modelos clássicos: acerto no teste por fonte e LOSO."""
    d = RES / "transformer_bert-base-portuguese-cased"
    dn = RES / "transformer_bert-base-portuguese-cased_normalizado"
    p_cl = RES / "dataset_oficial/v3.csv"
    if not existe(d / "loso.csv", d / "predicoes_teste.csv", p_cl):
        return
    cl = pd.read_csv(p_cl, index_col=0)
    # "original" = coluna text (com pontuação e maiúsculas); "normalizado" = text_model em minúsculas, a mesma
    # entrada dos modelos clássicos (sem as convenções de transcrição de cada fonte)
    versoes = {"original": d}
    if (dn / "loso.csv").exists() and (dn / "predicoes_teste.csv").exists():
        versoes["normalizado"] = dn
    loso = {v: pd.read_csv(p / "loso.csv").set_index("fonte") for v, p in versoes.items()}
    pred = {v: pd.read_csv(p / "predicoes_teste.csv") for v, p in versoes.items()}
    fontes = [f for f in FONTES if f in loso["original"].index]
    CINZA_CL = "#a3a29c"
    NOME = {"original": "BERTimbau, texto original", "normalizado": "BERTimbau, texto normalizado"}

    def marca(ax, x, y, versao, cor, s=70, label=None):
        """Original = anel vazado; normalizado = ponto cheio (a comparação justa com os clássicos)."""
        if versao == "original" and len(versoes) > 1:
            ax.scatter(x, y, s=s, facecolor=SUPERFICIE, edgecolor=cor, linewidth=1.8, zorder=3, label=label)
        else:
            ax.scatter(x, y, s=s, color=cor, edgecolor=SUPERFICIE, linewidth=1.5, zorder=4, label=label)

    def pontos(ax, classicos: pd.DataFrame, bert: dict):
        """Uma linha por fonte: os 4 clássicos em cinza (faixa = mín–máx) e o BERTimbau em azul; o rótulo de
        valor vai no BERTimbau normalizado (ou no original, se só ele existir)."""
        rotulado = "normalizado" if "normalizado" in bert else "original"
        idx = bert["original"].index
        y = np.arange(len(idx))[::-1]
        for i, (f, yi) in enumerate(zip(idx, y)):
            v = classicos.loc[f]
            ax.plot([v.min(), v.max()], [yi, yi], color=GRADE, linewidth=6, solid_capstyle="round", zorder=1)
            ax.scatter(v.values, [yi] * len(v), s=36, color=CINZA_CL, edgecolor=SUPERFICIE, linewidth=1, zorder=2,
                       label="Modelos clássicos (NB, LR, SVM, RF)" if i == 0 else None)
            if len(bert) > 1:
                ax.plot([bert["original"][f], bert["normalizado"][f]], [yi, yi], color=AZUL, alpha=0.35,
                        linewidth=1.2, zorder=2)
            for versao, serie in bert.items():
                marca(ax, [serie[f]], [yi], versao, AZUL, label=NOME[versao] if i == 0 else None)
            b = bert[rotulado][f]
            outros = [v.min(), v.max()] + [s[f] for s in bert.values()]
            txt = f"{b:.2f}".replace(".", ",")
            if b >= max(outros):
                ax.text(b + 0.025, yi, txt, va="center", ha="left", fontsize=8, color=TEXTO)
            elif b <= min(outros):
                ax.text(b - 0.025, yi, txt, va="center", ha="right", fontsize=8, color=TEXTO)
            else:  # no meio dos outros pontos: acima, para não cobrir nada
                ax.text(b, yi + 0.28, txt, va="bottom", ha="center", fontsize=8, color=TEXTO)
        ax.set_yticks(y, [CURTO.get(f, f) for f in idx])
        ax.axvline(0.5, color=TEXTO2, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
        ax.set_xlim(0, 1.05)
        estilo(ax, grade_y=False, grade_x=True)

    def legenda_acima(ax):
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXTO, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncols=len(versoes) + 1)

    # 1) LOSO por fonte + média
    classicos = cl[[f"loso_{f}" for f in fontes]].T.set_axis(fontes)
    media = f"Média ({len(fontes)} fontes)"
    classicos.loc[media] = classicos.mean()
    bert = {}
    for v, t in loso.items():
        bert[v] = t["acerto"].reindex(fontes)
        bert[v].loc[media] = bert[v].mean()
    fig, ax = plt.subplots(figsize=(10, 5.4))
    pontos(ax, classicos, bert)
    ax.axhline(0.5, color=GRADE, linewidth=1)
    legenda_acima(ax)
    rotulos(ax, x="Acerto na fonte que saiu do treino (validação)")
    titulo(ax, "Leave-one-source-out: BERTimbau x modelos clássicos (tracejado = 0,5; rótulo = texto normalizado)",
           pad=30)
    salvar(fig, "transformer_bert-base-portuguese-cased", "loso_vs_classicos")

    # 2) LOSO do BERTimbau: % previsto menor x % real de menores na fonte que saiu
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(fontes))[::-1]
    for f, yi in zip(fontes, y):
        real = loso["original"].loc[f, "pct_menor_val"]
        prev = {v: t.loc[f, "pct_previsto_menor"] for v, t in loso.items()}
        ax.plot([min(real, *prev.values()), max(real, *prev.values())], [yi, yi], color=GRADE, linewidth=2, zorder=1)
        ax.scatter([real], [yi], s=60, color=TEXTO2, zorder=2, marker="|", linewidths=2.5)
        for v, x in prev.items():
            marca(ax, [x], [yi], v, LARANJA, s=60)
    ax.scatter([], [], color=TEXTO2, marker="|", s=60, linewidths=2.5, label="% real de menores na fonte")
    for v in versoes:
        marca(ax, [], [], v, LARANJA, s=60, label=f"% previsto como menor ({v})")
    ax.set_yticks(y, [CURTO.get(f, f) for f in fontes])
    ax.set_xlim(-0.03, 1.03)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    estilo(ax, grade_y=False, grade_x=True)
    legenda_acima(ax)
    titulo(ax, "LOSO do BERTimbau: % previsto como menor x % real na fonte que saiu do treino", pad=30)
    salvar(fig, "transformer_bert-base-portuguese-cased", "loso_previsto_vs_real")

    # 3) acerto no teste por fonte (todas as fontes no treino)
    bert_t = {v: (p["pred"] == p["underage"]).groupby(p["source"]).mean().reindex(fontes) for v, p in pred.items()}
    classicos_t = cl[[f"teste_{f}" for f in fontes]].T.set_axis(fontes)
    fig, ax = plt.subplots(figsize=(10, 5))
    pontos(ax, classicos_t, bert_t)
    legenda_acima(ax)
    rotulos(ax, x="Acerto no teste (todas as fontes no treino)")
    titulo(ax, "Acerto no teste por fonte: BERTimbau x modelos clássicos (tracejado = 0,5; rótulo = texto normalizado)",
           pad=30)
    salvar(fig, "transformer_bert-base-portuguese-cased", "teste_por_fonte_vs_classicos")
    INDICE["transformer_bert-base-portuguese-cased"] = (
        "Transformer (BERTimbau, treino completo na v3): curva de loss e métricas por época; acerto no teste por "
        "fonte e leave-one-source-out comparados com NB, LR, SVM e RF (outputs/results/dataset_oficial/v3.csv), "
        "com o texto original (anel) e normalizado como a entrada dos clássicos (ponto cheio); % previsto menor x "
        "% real no LOSO.")


# ============================== dataset ==============================

COR_CLASSE = {"menor": LARANJA, "maior": AZUL, "misto": "#a3a29c"}
DIVERGENTE = LinearSegmentedColormap.from_list(
    "div_azul_vermelho", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f4b3b2", "#e34948", "#8a1c1c"])


def _classe_da_fonte(df) -> dict:
    """menor / maior / misto (nenhuma classe com >= 90% da fonte)."""
    frac = df.groupby("source")["underage"].mean()
    return {f: "menor" if v >= 0.9 else "maior" if v <= 0.1 else "misto" for f, v in frac.items()}


def _barras_correlacao(ax, d: pd.DataFrame, n=12):
    top = d.head(n).iloc[::-1]
    cores = ["#e34948" if v > 0 else AZUL for v in top["pearson_r"]]
    ax.barh(top["atributo"], top["pearson_r"], color=cores, height=0.7)
    ax.axvline(0, color=TEXTO2, linewidth=0.8)
    for y, v in enumerate(top["pearson_r"]):
        ax.text(v + (0.01 if v >= 0 else -0.01), y, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=7, color=TEXTO2)
    lim = top["pearson_r"].abs().max() * 1.25  # folga p/ os rótulos de valor
    ax.set_xlim(-lim, lim)
    estilo(ax, grade_y=False, grade_x=True)
    ax.tick_params(axis="y", labelsize=8)


def dataset():
    p = Path("data/final/textage_pt_prepared.parquet")
    if not existe(p):
        return
    df = pd.read_parquet(p)
    df["classe"] = np.where(df["underage"], "menor", "maior")
    classe_fonte = _classe_da_fonte(df)
    ordem = df["source"].value_counts().index.tolist()  # maior -> menor
    pasta = "dataset"
    for velho in (PLOTS / pasta).glob("*.png"):
        velho.unlink()

    # 01 — textos por fonte e classe
    cont = df.groupby(["source", "classe"]).size().unstack(fill_value=0).reindex(ordem[::-1])
    fig, ax = plt.subplots(figsize=(9, 4))
    esq = np.zeros(len(cont))
    for c in ["maior", "menor"]:
        ax.barh(cont.index, cont[c], left=esq, color=COR_CLASSE[c], height=0.65, label=f"{c.capitalize()} de idade",
                edgecolor=SUPERFICIE, linewidth=2)
        esq += cont[c].to_numpy()
    for y, t in enumerate(esq):
        ax.text(t + esq.max() * 0.01, y, f"{int(t):,}".replace(",", "."), va="center", fontsize=8, color=TEXTO2)
    estilo(ax, grade_y=False, grade_x=True)
    ax.set_xlim(0, esq.max() * 1.12)
    n_menor = int(df["underage"].sum())
    titulo(ax, f"Textos por fonte e classe: {len(df):,} no total ".replace(",", ".")
           + f"({n_menor / len(df):.1%} menor, {1 - n_menor / len(df):.1%} maior)".replace(".", ","))
    rotulos(ax, "Nº de textos")
    legenda(ax, loc="lower right")
    salvar(fig, pasta, "01_textos_por_fonte_e_classe")

    # 02 — comprimento
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    bins = np.arange(0, 101, 2)
    for c in ["maior", "menor"]:
        ax1.hist(df.loc[df["classe"] == c, "n_words"].clip(upper=100), bins=bins, histtype="step", linewidth=2,
                 color=COR_CLASSE[c], label=f"{c.capitalize()} de idade", density=True)
    estilo(ax1)
    rotulos(ax1, "Nº de palavras (textos > 100 contam em 100)", "Proporção dos textos")
    titulo(ax1, "Comprimento por classe")
    legenda(ax1, loc="upper right")
    dados = [df.loc[df["source"] == f, "n_words"] for f in ordem[::-1]]
    bp = ax2.boxplot(dados, vert=False, showfliers=False, patch_artist=True, widths=0.55,
                     medianprops={"color": TEXTO, "linewidth": 1.5}, whiskerprops={"color": TEXTO2},
                     capprops={"color": TEXTO2}, boxprops={"linewidth": 0})
    for caixa, f in zip(bp["boxes"], ordem[::-1]):
        caixa.set_facecolor(COR_CLASSE[classe_fonte[f]])
    ax2.set_yticks(range(1, len(ordem) + 1), ordem[::-1])
    estilo(ax2, grade_y=False, grade_x=True)
    rotulos(ax2, "Nº de palavras (sem outliers)")
    titulo(ax2, "Comprimento por fonte (cor = classe da fonte)")
    salvar(fig, pasta, "02_comprimento")

    # 04 — palavras mais características de cada classe (log-odds, suavizado)
    from sklearn.feature_extraction.text import CountVectorizer
    amostra = df.groupby("classe", group_keys=False).sample(n=min(20_000, df["classe"].value_counts().min()),
                                                           random_state=42)
    cv = CountVectorizer(min_df=20)
    X = cv.fit_transform(amostra["text"].astype(str).str.lower())
    vocab = cv.get_feature_names_out()
    y = (amostra["classe"] == "menor").to_numpy()
    cm, cM = np.asarray(X[y].sum(axis=0)).ravel() + 1, np.asarray(X[~y].sum(axis=0)).ravel() + 1
    lo = np.log(cm / cm.sum()) - np.log(cM / cM.sum())
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (c, idx) in zip(axes, [("menor", np.argsort(-lo)[:15]), ("maior", np.argsort(lo)[:15])]):
        vals = np.abs(lo[idx])[::-1]
        ax.barh(vocab[idx][::-1], vals, color=COR_CLASSE[c], height=0.7)
        estilo(ax, grade_y=False, grade_x=True)
        rotulos(ax, "Log-odds (quantas vezes mais comum, em log)")
        titulo(ax, f"Mais características de '{c} de idade'")
    fig.suptitle("Palavras que mais distinguem as classes (amostra de 20 mil textos por classe)",
                 x=0.01, ha="left", color=TEXTO, fontsize=12)
    salvar(fig, pasta, "04_palavras_caracteristicas")

    # 05 e 06 — atributos por classe e por fonte
    destaque = ["type_token_ratio", "avg_sentence_length", "uppercase_ratio",
                "first_person_ratio", "laughter_marker", "avg_syllables_per_word"]
    medias_c = df.groupby("classe")[destaque].mean()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, a in zip(axes.flat, destaque):
        vals = [medias_c.loc["menor", a], medias_c.loc["maior", a]]
        ax.bar(["Menor", "Maior"], vals, color=[COR_CLASSE["menor"], COR_CLASSE["maior"]], width=0.6)
        for x, v in enumerate(vals):
            ax.text(x, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8, color=TEXTO2)
        ax.set_ylim(0, max(vals) * 1.18)
        estilo(ax)
        titulo(ax, a)
    fig.suptitle("Atributos linguísticos: média por classe", x=0.01, ha="left", color=TEXTO, fontsize=12)
    salvar(fig, pasta, "05_atributos_por_classe")

    medias_f = df.groupby("source")[destaque].mean().reindex(ordem)
    curtos = [CURTO.get(f, f) for f in ordem]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, a in zip(axes.flat, destaque):
        vals = medias_f[a].to_numpy()
        ax.bar(curtos, vals, color=[COR_CLASSE[classe_fonte[f]] for f in ordem], width=0.7)
        ax.set_ylim(0, vals.max() * 1.1)
        estilo(ax)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
        titulo(ax, a)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COR_CLASSE[c], label=r) for c, r in
                        [("menor", "Fonte de menores"), ("maior", "Fonte de maiores"), ("misto", "Fonte mista")]],
               loc="upper right", ncols=3, frameon=False, fontsize=9)
    fig.suptitle("Atributos linguísticos: média por fonte", x=0.01, ha="left", color=TEXTO, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    salvar(fig, pasta, "06_atributos_por_fonte")

    # 08 — matriz de correlação entre atributos (só triângulo inferior)
    c = RES / "dataset/matriz_correlacao_atributos.csv"
    if c.exists():
        m = pd.read_csv(c, index_col=0)
        mask = np.triu(np.ones_like(m, dtype=bool))
        fig, ax = plt.subplots(figsize=(11, 9.5))
        im = ax.imshow(np.ma.array(m.values, mask=mask), cmap=DIVERGENTE, vmin=-1, vmax=1)
        ax.set_xticks(range(len(m)), m.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(m)), m.index, fontsize=7)
        ax.tick_params(colors=TEXTO2, length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.6)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=TEXTO2, labelsize=8)
        titulo(ax, "Correlação entre atributos (|r| alto = redundantes)")
        salvar(fig, pasta, "08_matriz_correlacao_atributos")

    # 09 — correlação com a classe no dataset inteiro
    c = RES / "dataset/correlacao_classe_underage.csv"
    if c.exists():
        fig, ax = plt.subplots(figsize=(7, 5))
        _barras_correlacao(ax, pd.read_csv(c), n=15)
        titulo(ax, "Correlação atributo × classe (vermelho = mais em menores)")
        rotulos(ax, "r (point-biserial) com menor = 1")
        salvar(fig, pasta, "09_correlacao_classe")

    INDICE["dataset"] = ("Exploração do dataset: fontes e classes, comprimento, palavras características, "
                         "atributos por classe/fonte e correlações. Cor laranja = menor, azul = maior, cinza = fonte mista.")


NOMES_FONTES_NOVAS = {"+Olimpíada": "+ Olimpíada", "+PEUL-1980": "+ PEUL-1980", "+SP2010": "+ SP2010",
                      "+NURC-Recife": "+ NURC-Recife", "+MuPe": "+ MuPe", "+Olimpíada+PEUL": "+ Olimp. + PEUL",
                      "+Olimpíada+PEUL+SP2010": "+ Olimp. + PEUL + SP2010", "+todas": "+ todas as 5"}


def fontes_novas():
    """Cada fonte candidata sozinha no treino atual (testar_cada_fonte_nova.py) e o conjunto sugerido."""
    partes = [RES / "cada_fonte_nova/cada_fonte_nova.csv", RES / "cada_fonte_nova/conjunto_sugerido.csv"]
    if not existe(partes[0]):
        return
    df = pd.concat([pd.read_csv(p) for p in partes if p.exists()]).drop_duplicates(["variante", "algoritmo"])
    variantes = [v for v in NOMES_FONTES_NOVAS if v in set(df["variante"])]
    pasta = "fontes_novas"
    cols = [f"loso_{f}" for f in FONTES_V1] + ["loso_media_originais", "f1_val"]
    ref = df[df["variante"] == "atual"].set_index("algoritmo")[cols]

    # 01 — ganho/perda por fonte original (média dos 4 algoritmos), heatmap divergente
    delta = (df.set_index(["variante", "algoritmo"])[cols] - ref).groupby(level="variante").mean().loc[variantes]
    fig, ax = plt.subplots(figsize=(10.5, 0.55 * len(variantes) + 1.8))
    m = delta.values
    ax.imshow(m, cmap=DIVERGENTE.reversed(), vmin=-0.5, vmax=0.5, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, (f"{m[i, j]:+.2f}" if abs(m[i, j]) >= 0.005 else "0.00").replace(".", ","), ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(m[i, j]) > 0.3 else TEXTO, fontweight="bold" if j >= 6 else "normal")
    ax.set_xticks(range(len(cols)), [CURTO[f] for f in FONTES_V1] + ["Média\nLOSO", "F1\nvalidação"])
    ax.set_yticks(range(len(variantes)), [NOMES_FONTES_NOVAS[v] for v in variantes])
    ax.axvline(5.5, color=SUPERFICIE, linewidth=4)
    ax.tick_params(colors=TEXTO2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    titulo(ax, "Ganho (azul) e perda (vermelho) no acerto de cada fonte original quando ela sai do treino\n"
               "diferença para o dataset atual, média dos 4 algoritmos")
    salvar(fig, pasta, "01_ganho_perda_por_fonte")

    # 02 — F1 de validação x generalização (SVM linear), valores absolutos
    svm = df[df["algoritmo"] == "SVM linear"].set_index("variante")
    ordem = ["atual"] + variantes
    fig, ax = plt.subplots(figsize=(12, 4.6))
    barras(ax, ["Atual"] + [NOMES_FONTES_NOVAS[v].replace(" + ", "\n+").replace("+ ", "+") for v in variantes],
           {"F1 macro na validação": (svm.loc[ordem, "f1_val"].values, AZUL),
            "Acerto na fonte excluída (LOSO, média das 6 originais)": (svm.loc[ordem, "loso_media_originais"].values,
                                                                        LARANJA)})
    legenda_topo(ax)
    rotulos(ax, y="Métrica (validação)")
    titulo(ax, "SVM linear: desempenho na validação x generalização para fonte nunca vista")
    salvar(fig, pasta, "02_f1_vs_loso_svm")

    # 03 — acerto absoluto por fonte excluída, incluindo as fontes novas (SVM linear)
    novas = ["Olimpíada", "PEUL-1980", "SP2010", "NURC-Recife", "MuPe"]
    todas_cols = [f"loso_{f}" for f in FONTES_V1 + novas]
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(ordem) + 1.8))
    heatmap(ax, svm.loc[ordem, todas_cols].values, ["Atual"] + [NOMES_FONTES_NOVAS[v] for v in variantes],
            [CURTO[f] for f in FONTES_V1] + novas)
    ax.axvline(5.5, color=SUPERFICIE, linewidth=4)
    titulo(ax, "SVM linear: acerto na fonte excluída do treino (em branco: fonte fora da variante)")
    salvar(fig, pasta, "03_loso_por_fonte_svm")
    INDICE[pasta] = ("Fontes candidatas (Olimpíada, PEUL-1980, SP2010, NURC-Recife, MuPe) adicionadas uma a uma e em "
                     "conjunto ao treino atual, em memória (dataset oficial inalterado). 01: ganho/perda no LOSO de "
                     "cada fonte original; 02: F1 x LOSO; 03: LOSO absoluto de todas as fontes.")


def olimpiada_sem_essay_br():
    p = RES / "olimpiada/olimpiada_sem_essay_br.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    svm = df[df["algoritmo"] == "SVM linear"].set_index("variante")
    nomes = {"atual": "Atual", "+Olimpiada": "+ Olimpíada", "+Olimpiada-EssayBR": "+ Olimpíada\n− Essay-BR",
             "+Olimpiada-EssayBR+fala_adulta": "+ Olimpíada\n− Essay-BR\n+ fala adulta"}
    variantes = [v for v in nomes if v in svm.index]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    barras(ax, [nomes[v] for v in variantes],
           {"Média das 6 originais": (svm.loc[variantes, "loso_media_originais"].values, AZUL),
            "Olimpíada": (svm.loc[variantes, "loso_Olimpíada"].values, LARANJA),
            "Essay-BR": (svm.loc[variantes, "loso_Essay-BR"].values, AQUA)})
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXTO, loc="upper center", ncols=3)
    rotulos(ax, y="Acerto na fonte fora do treino")
    titulo(ax, "SVM linear: sem o Essay-BR, a Olimpíada vira a única escrita de adolescentes e deixa de ser reconhecida")
    salvar(fig, "olimpiada_sem_essay_br", "loso_olimpiada_essay")
    INDICE["olimpiada_sem_essay_br"] = ("Olimpíada (Poema, Memórias, Crônica) com e sem o Essay-BR: média do LOSO sobe, "
                                        "mas o acerto na própria Olimpíada cai quando ela é a única fonte do tipo.")


def dataset_oficial():
    """v1 (6 fontes) x v2 (9 fontes) x v3 (8 fontes, sem Essay-BR e PT-PT): scripts/artigo/avaliar_dataset_oficial.py."""
    ps = {"v1 (6 fontes)": RES / "dataset_oficial/v1_6fontes.csv", "v2 (9 fontes)": RES / "dataset_oficial/v2.csv",
          "v3 (8 fontes)": RES / "dataset_oficial/v3.csv"}
    if not existe(*ps.values()):
        return
    vs = {k: pd.read_csv(p, index_col=0) for k, p in ps.items()}
    v3 = vs["v3 (8 fontes)"]
    algos = list(v3.index)
    pasta = "dataset_oficial"
    # LOSO médio nas fontes presentes nas três versões (as 6 da v1 sem o Essay-BR)
    comuns = [f for f in FONTES_V1 if f != "Essay-BR"]
    for v in vs.values():
        v["loso_media_comuns"] = v[[f"loso_{f}" for f in comuns]].mean(axis=1)

    # 01 — F1 no teste e LOSO médio (5 fontes comuns), por versão e algoritmo
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (col, tit) in zip(axes, [("f1_test", "F1 macro no teste"),
                                     ("loso_media_comuns", "Acerto na fonte excluída (LOSO, média das 5 fontes comuns)")]):
        barras(ax, algos, {k: (v.loc[algos, col].values, cor)
                           for (k, v), cor in zip(vs.items(), [AZUL, LARANJA, AQUA])})
        legenda_topo(ax)
        titulo(ax, tit)
    rotulos(axes[0], y="Métrica")
    salvar(fig, pasta, "01_v1_v2_v3")

    # 02 — acerto por fonte no teste (v3), todas as fontes
    fontes = [c.removeprefix("teste_") for c in v3.columns if c.startswith("teste_")]
    curto = {**CURTO, "Olimpíada": "Olimpíada", "PEUL-1980": "PEUL-1980", "SP2010": "SP2010"}
    fig, ax = plt.subplots(figsize=(12, 3.4))
    heatmap(ax, v3[[f"teste_{f}" for f in fontes]].values, algos, [curto[f] for f in fontes])
    titulo(ax, "v3: acerto por fonte no teste (treino com todas as fontes)")
    salvar(fig, pasta, "02_acerto_teste_por_fonte_v3")

    # 03 — LOSO por fonte (v3), todas as fontes
    fig, ax = plt.subplots(figsize=(12, 3.4))
    heatmap(ax, v3[[f"loso_{f}" for f in fontes]].values, algos, [curto[f] for f in fontes])
    titulo(ax, "v3: acerto na fonte quando ela sai do treino (leave-one-source-out)")
    salvar(fig, pasta, "03_loso_por_fonte_v3")
    INDICE[pasta] = ("Dataset oficial v1 (6 fontes) x v2 (9 fontes) x v3 (8 fontes, sem Essay-BR e sem o PT-PT do "
                     "CHILDES, maiores nivelados): F1 no teste, LOSO médio nas 5 fontes comuns e acerto por fonte.")


def tetos():
    """Configurações de tetos por fonte × classe (scripts/artigo/testar_tetos.py)."""
    p = RES / "tetos/tetos.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    media = df.groupby("config")[["acerto_medio_fontes_teste", "loso_media_9", "teste_Discurso & Gramática",
                                  "teste_PEUL-1980"]].mean()
    nomes = {"A_v2_atual": "A. v2 atual", "B_maior_nivelado": "B. maior\nnivelado",
             "C_nivelado_essay20": "C. nivelado\n+ Essay 20k", "D_nivelado_essay5": "D. nivelado\n+ Essay 5k",
             "E_sem_tetos": "E. sem tetos"}
    fig, ax = plt.subplots(figsize=(12, 4.8))
    barras(ax, [nomes[c] for c in media.index],
           {"Acerto médio por fonte (teste)": (media["acerto_medio_fontes_teste"].values, AZUL),
            "LOSO médio (9 fontes)": (media["loso_media_9"].values, LARANJA),
            "D&G no teste (idade no mesmo gênero)": (media["teste_Discurso & Gramática"].values, AQUA),
            "PEUL no teste (idade no mesmo gênero)": (media["teste_PEUL-1980"].values, AMARELO)})
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXTO, loc="upper center", ncols=4)
    rotulos(ax, y="Métrica (média de NB, LR e SVM)")
    titulo(ax, "Configurações de tetos por fonte × classe (média de NB, LR e SVM)")
    salvar(fig, "tetos", "comparacao_configuracoes")

    svm = df[df["algoritmo"] == "SVM linear"].set_index("config")
    fontes = [f for f in FONTES if f"loso_{f}" in svm.columns]
    delta = svm[[f"loso_{f}" for f in fontes]] - svm.loc["A_v2_atual", [f"loso_{f}" for f in fontes]]
    delta = delta.drop(index="A_v2_atual")
    fig, ax = plt.subplots(figsize=(11, 3.4))
    m = delta.values
    ax.imshow(m, cmap=DIVERGENTE.reversed(), vmin=-0.25, vmax=0.25, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:+.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(m[i, j]) > 0.15 else TEXTO)
    ax.set_xticks(range(len(fontes)), [CURTO[f] for f in fontes])
    ax.set_yticks(range(len(delta)), [nomes[c].replace("\n", " ") for c in delta.index])
    ax.tick_params(colors=TEXTO2, labelsize=9, length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    titulo(ax, "SVM linear: LOSO de cada fonte em relação à v2 atual (azul = melhor, vermelho = pior)")
    salvar(fig, "tetos", "loso_por_fonte_vs_v2")
    INDICE["tetos"] = ("Teste dos tetos por fonte × classe: v2 atual x classe maior nivelada (com Essay-BR 5k/10k/20k) "
                       "x sem tetos. Split fixo, tetos dentro de cada partição.")


def tetos_seeds():
    """Teste dos tetos repetido com vários splits (scripts/artigo/testar_tetos.py --seeds)."""
    p = RES / "tetos/tetos_seeds.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    metricas = {"acerto_medio_fontes_teste": ("Acerto médio por fonte (teste)", AZUL),
                "loso_media_9": ("LOSO médio (9 fontes)", LARANJA),
                "teste_Discurso & Gramática": ("D&G no teste (idade no mesmo gênero)", AQUA),
                "teste_PEUL-1980": ("PEUL no teste (idade no mesmo gênero)", AMARELO)}
    nomes = {"A_v2_atual": "A. v2 atual", "B_maior_nivelado": "B. maior\nnivelado",
             "C_nivelado_essay20": "C. nivelado\n+ Essay 20k", "D_nivelado_essay5": "D. nivelado\n+ Essay 5k",
             "E_sem_tetos": "E. sem tetos"}
    n_seeds = df["seed"].nunique()
    por_seed = df.groupby(["config", "seed"])[list(metricas)].mean()  # média dos 3 algoritmos em cada split
    media, desvio = por_seed.groupby("config").mean(), por_seed.groupby("config").std()

    # 1) valores absolutos, com a barra de erro = desvio padrão entre os splits
    fig, ax = plt.subplots(figsize=(12, 4.8))
    barras(ax, [nomes[c] for c in media.index], {r: (media[m].values, cor) for m, (r, cor) in metricas.items()},
           rotulo_valores=False)
    largura = 0.8 / len(metricas)
    for i, m in enumerate(metricas):
        pos = np.arange(len(media)) - 0.4 + largura * (i + 0.5)
        ax.errorbar(pos, media[m].values, yerr=desvio[m].values, fmt="none", ecolor=TEXTO, elinewidth=1, capsize=3)
        for px, v in zip(pos, media[m].values):
            ax.text(px, v + desvio[m].max() + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXTO2)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXTO, loc="upper center", ncols=4)
    rotulos(ax, y="Métrica (média de NB, LR e SVM)")
    titulo(ax, f"Tetos por fonte × classe em {n_seeds} splits (barra de erro = desvio padrão entre os splits)")
    salvar(fig, "tetos", "comparacao_configuracoes_seeds")

    # 2) diferença para a A no mesmo split: ponto = cada split, traço = média
    delta = (por_seed - por_seed.xs("A_v2_atual", level="config")).drop(index="A_v2_atual", level="config")
    outras = [c for c in nomes if c != "A_v2_atual"]
    fig, axs = plt.subplots(1, len(metricas), figsize=(13, 4), sharey=True)
    lim = max(0.05, float(np.abs(delta.values).max()) * 1.15)
    for ax, (m, (r, cor)) in zip(axs, metricas.items()):
        ax.axhline(0, color=TEXTO2, linewidth=1)
        for j, c in enumerate(outras):
            v = delta.xs(c, level="config")[m].values
            ax.scatter(np.full(len(v), j), v, s=18, color=cor, alpha=0.75, zorder=3)
            ax.plot([j - 0.25, j + 0.25], [v.mean()] * 2, color=TEXTO, linewidth=2, zorder=4)
        ax.set_xticks(range(len(outras)), [c[0] for c in outras])
        ax.set_ylim(-lim, lim)
        estilo(ax)
        ax.set_title(r, fontsize=9, color=TEXTO)
    axs[0].set_ylabel("Diferença para a A (mesmo split)", color=TEXTO2)
    fig.suptitle(f"Cada configuração menos a v2 atual (A), em {n_seeds} splits: ponto = um split, traço = média. "
                 "Acima de 0 = melhor que A", fontsize=10, color=TEXTO, x=0.01, ha="left")
    salvar(fig, "tetos", "diferenca_para_v2_seeds")
    INDICE["tetos"] = INDICE.get("tetos", "") + (f" Arquivos *_seeds: o mesmo teste em {n_seeds} splits (média ± "
                                                  "desvio e diferença para a v2 atual dentro de cada split).")


def sem_essay_ptpt():
    """Sem Essay-BR e sem o PT-PT do CHILDES: tetos do lado maior (scripts/exploratorio/testar_sem_essay_ptpt.py)."""
    p = RES / "sem_essay_ptpt/sem_essay_ptpt.csv"
    if not existe(p):
        return
    df = pd.read_csv(p)
    metricas = {"f1_val": ("F1 macro (validação)", AZUL),
                "loso_media_comuns": ("LOSO médio (8 fontes comuns)", LARANJA),
                "val_Discurso & Gramática": ("D&G na validação", AQUA),
                "val_PEUL-1980": ("PEUL na validação", AMARELO)}
    nomes = {"R_v2_atual": "v2 atual\n(referência)", "A_tetos_atuais": "A. tetos\natuais (61/39)",
             "A_pesos": "A + pesos\nde classe", "B_b2w_reduzido": "B. B2W\nreduzido",
             "C_maior_nivelado": "C. maiores\nnivelados (escolhida)"}
    n_seeds = df["seed"].nunique()
    por_seed = df.groupby(["config", "seed"])[list(metricas)].mean()
    media, desvio = por_seed.groupby("config").mean().reindex(nomes), por_seed.groupby("config").std().reindex(nomes)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    barras(ax, list(nomes.values()), {r: (media[m].values, cor) for m, (r, cor) in metricas.items()},
           rotulo_valores=False)
    largura = 0.8 / len(metricas)
    for i, m in enumerate(metricas):
        pos = np.arange(len(media)) - 0.4 + largura * (i + 0.5)
        ax.errorbar(pos, media[m].values, yerr=desvio[m].values, fmt="none", ecolor=TEXTO, elinewidth=1, capsize=3)
        for px, v in zip(pos, media[m].values):
            ax.text(px, v + desvio[m].max() + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXTO2)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXTO, loc="upper center", ncols=4)
    rotulos(ax, y="Métrica (média de NB, LR e SVM)")
    titulo(ax, f"Sem Essay-BR e sem PT-PT: tetos do lado maior em {n_seeds} splits (barra de erro = desvio)")
    salvar(fig, "sem_essay_ptpt", "comparacao_configuracoes")
    INDICE["sem_essay_ptpt"] = ("Teste da v0.3.0: dataset sem o Essay-BR e sem o português europeu do CHILDES, com "
                                "4 formas de tratar o desbalanceamento (5 splits, validação). Escolhida a C.")


def escrever_indice():
    linhas = ["# Gráficos: TextAge-PT", "",
              "Gerado por `scripts/exploratorio/gerar_graficos.py`. Uma pasta por experimento.", ""]
    for pasta in sorted(INDICE):
        if (PLOTS / pasta).exists():
            arquivos = ", ".join(sorted(f.name for f in (PLOTS / pasta).glob("*.png")))
            linhas += [f"## {pasta}/", INDICE[pasta], f"Arquivos: {arquivos}", ""]
    (PLOTS / "LEIAME.md").write_text("\n".join(linhas), encoding="utf-8")
    print(f"  📄 {PLOTS / 'LEIAME.md'}")


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})
    for f in [dataset, baseline_tfidf_nb, loso_tfidf_nb, loso_atributos_rf, atributos_classificadores,
              comparacao_algoritmos_tfidf, curvas_aprendizado, varredura_max_features, remover_termos_de_fonte,
              vocab_compartilhado, ordem_palavras_embaralhada, idade_real_dentro_da_fonte, fala_informal,
              peso_b2w_menor, stopwords, sem_essay_br, reducao_essay_br, transformers, fontes_novas,
              olimpiada_sem_essay_br, dataset_oficial, tetos, tetos_seeds, sem_essay_ptpt,
              transformer_teste_e_loso]:
        print(f"▶ {f.__name__}")
        f()
    escrever_indice()


if __name__ == "__main__":
    main()
