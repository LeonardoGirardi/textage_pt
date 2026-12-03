"""
scripts/exploratorio/gerar_relatorio_pdf.py

Gera o relatório completo do trabalho até aqui (para o orientador): método,
passo a passo da construção do dataset, cada experimento com motivação,
método, referência, resultado, gráfico e interpretação, ferramentas usadas
e referências bibliográficas.

Os números NÃO são digitados à mão: são lidos dos arquivos de resultado em
outputs/results/ (os mesmos que scripts/exploratorio/gerar_graficos.py usa) e do
dataset em data/final/. Se um experimento for rodado de novo, basta gerar
o relatório de novo.

Pré-requisitos: rodar os experimentos e depois
    python scripts/exploratorio/gerar_graficos.py

Uso:
    python scripts/exploratorio/gerar_relatorio_pdf.py

Gera: outputs/relatorio/relatorio_textage_pt.pdf
"""

import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import gerar_graficos as gg  # noqa: E402  (reaproveita os leitores dos relatórios .txt)
from src.features.extract_features import FEATURE_COLUMNS  # noqa: E402

RES, PLOTS = Path("outputs/results"), Path("outputs/plots")
OUT = Path("outputs/relatorio/relatorio_textage_pt.pdf")
FONTES = gg.FONTES
CURTO = gg.CURTO

# ============================== estilo ==============================

_DJ = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DJ", _DJ + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DJ-B", _DJ + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DJM", _DJ + "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("DJ", normal="DJ", bold="DJ-B", italic="DJ", boldItalic="DJ-B")

AZUL, CINZA, TINTA = colors.HexColor("#1c5cab"), colors.HexColor("#52514e"), colors.HexColor("#0b0b0b")
FUNDO_CAIXA, BORDA = colors.HexColor("#eef4fc"), colors.HexColor("#c9c8c2")

S = {
    "capa_t": ParagraphStyle("capa_t", fontName="DJ-B", fontSize=24, leading=30, textColor=TINTA, alignment=TA_CENTER),
    "capa_s": ParagraphStyle("capa_s", fontName="DJ", fontSize=12.5, leading=18, textColor=CINZA, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="DJ-B", fontSize=16, leading=21, textColor=AZUL, spaceBefore=6, spaceAfter=8,
                         keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="DJ-B", fontSize=12.5, leading=16, textColor=TINTA, spaceBefore=10, spaceAfter=5,
                         keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName="DJ-B", fontSize=10, leading=13, textColor=CINZA, spaceBefore=6, spaceAfter=2,
                         keepWithNext=1),
    "p": ParagraphStyle("p", fontName="DJ", fontSize=9.5, leading=13.8, textColor=TINTA, alignment=TA_JUSTIFY, spaceAfter=5),
    "li": ParagraphStyle("li", fontName="DJ", fontSize=9.5, leading=13.5, textColor=TINTA, leftIndent=12, bulletIndent=2,
                         spaceAfter=2),
    "cap": ParagraphStyle("cap", fontName="DJ", fontSize=8.3, leading=11, textColor=CINZA, alignment=TA_CENTER,
                          spaceBefore=2, spaceAfter=8),
    "cel": ParagraphStyle("cel", fontName="DJ", fontSize=8, leading=10, textColor=TINTA),
    "celb": ParagraphStyle("celb", fontName="DJ-B", fontSize=8, leading=10, textColor=colors.white),
    "caixa": ParagraphStyle("caixa", fontName="DJ", fontSize=9.3, leading=13.3, textColor=TINTA, alignment=TA_JUSTIFY),
    "ref": ParagraphStyle("ref", fontName="DJ", fontSize=8.6, leading=11.8, textColor=TINTA, leftIndent=14,
                          firstLineIndent=-14, spaceAfter=3),
    "code": ParagraphStyle("code", fontName="DJM", fontSize=8, leading=10.5, textColor=TINTA, leftIndent=8,
                           backColor=colors.HexColor("#f5f5f3"), borderPadding=4, spaceBefore=3, spaceAfter=6),
}
LARGURA = A4[0] - 4.4 * cm


class Doc(SimpleDocTemplate):
    """Registra H1/H2 no sumário e nos marcadores do PDF."""

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            nivel = 0 if f.style.name == "h1" else 1
            chave = f"sec{id(f)}"
            self.canv.bookmarkPage(chave)
            self.canv.addOutlineEntry(f.getPlainText(), chave, level=nivel, closed=False)
            self.notify("TOCEntry", (nivel, f.getPlainText(), self.page, chave))


def rodape(canv, doc):
    canv.saveState()
    canv.setFont("DJ", 7.5)
    canv.setFillColor(CINZA)
    canv.drawString(2.2 * cm, 1.2 * cm, "TextAge-PT: relatório de experimentos")
    canv.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"página {doc.page}")
    canv.restoreState()


# ============================== blocos ==============================

story = []
_fig_n = [0]
_tab_n = [0]


def h1(t):
    story.append(Paragraph(t, S["h1"]))


def h2(t):
    story.append(Paragraph(t, S["h2"]))


def h3(t):
    story.append(Paragraph(t, S["h3"]))


def p(t):
    story.append(Paragraph(t, S["p"]))


def bullets(itens):
    for i in itens:
        story.append(Paragraph(i, S["li"], bulletText="•"))
    story.append(Spacer(1, 3))


def code(t):
    story.append(Paragraph(t.replace("\n", "<br/>"), S["code"]))


def caixa(titulo, texto):
    t = Table([[Paragraph(f"<b>{titulo}</b><br/>{texto}", S["caixa"])]], colWidths=[LARGURA])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), FUNDO_CAIXA), ("BOX", (0, 0), (-1, -1), 0.6, AZUL),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(Spacer(1, 3))
    story.append(t)
    story.append(Spacer(1, 7))


def tabela(linhas, larguras=None, legenda=None, alinhar_num=True):
    """linhas[0] = cabeçalho. Células viram Paragraph (quebra de linha automática)."""
    dados = [[Paragraph(str(c), S["celb"]) for c in linhas[0]]]
    dados += [[Paragraph(str(c), S["cel"]) for c in lin] for lin in linhas[1:]]
    if larguras is None:
        larguras = [LARGURA / len(linhas[0])] * len(linhas[0])
    else:
        tot = sum(larguras)
        larguras = [LARGURA * w / tot for w in larguras]
    t = Table(dados, colWidths=larguras, repeatRows=1)
    estilo = [("BACKGROUND", (0, 0), (-1, 0), AZUL), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("LINEBELOW", (0, 0), (-1, -1), 0.3, BORDA), ("TOPPADDING", (0, 0), (-1, -1), 3),
              ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4),
              ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for i in range(1, len(dados)):
        if i % 2 == 0:
            estilo.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f7f5")))
    t.setStyle(TableStyle(estilo))
    bloco = [t]
    if legenda:
        _tab_n[0] += 1
        bloco.insert(0, Paragraph(f"<b>Tabela {_tab_n[0]}.</b> {legenda}", S["cap"]))
    story.append(KeepTogether(bloco) if len(linhas) < 18 else bloco[0])
    if len(linhas) >= 18 and legenda:
        story.extend(bloco[1:])
    story.append(Spacer(1, 6))


def fig(caminho, legenda, largura=1.0):
    caminho = Path(caminho)
    if not caminho.exists():
        p(f"<i>[figura ausente: {caminho}; rode scripts/exploratorio/gerar_graficos.py]</i>")
        return
    w, h = PILImage.open(caminho).size
    lw = LARGURA * largura
    lh = lw * h / w
    maxh = 20 * cm
    if lh > maxh:
        lw, lh = lw * maxh / lh, maxh
    _fig_n[0] += 1
    story.append(KeepTogether([Image(str(caminho), width=lw, height=lh),
                               Paragraph(f"<b>Figura {_fig_n[0]}.</b> {legenda} <font color='#8a8984'>"
                                         f"[{caminho}]</font>", S["cap"])]))


def f2(x, casas=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/d"
    return f"{x:.{casas}f}".replace(".", ",")


def pct(x, casas=1):
    return f"{x * 100:.{casas}f}%".replace(".", ",")


def milhar(n):
    return f"{int(n):,}".replace(",", ".")


def pt_num(texto):
    """Converte números no formato inglês de um texto (1,234.5) para o português (1.234,5)."""
    return texto.replace(",", "\0").replace(".", ",").replace("\0", ".")


# ============================== dados ==============================

def carregar():
    d = {}
    d["prep"] = pd.read_parquet("data/final/textage_pt_prepared.parquet")
    d["splits"] = pd.read_csv("data/final/textage_pt_splits.csv", usecols=["source", "underage", "split", "group_id"],
                              low_memory=False)
    d["limpeza"] = json.loads((RES / "dataset/relatorio_limpeza.json").read_text())
    d["alg"] = pd.read_csv(RES / "tfidf_algoritmos/comparacao_algoritmos.csv", index_col=0)
    d["mf"] = pd.read_csv(RES / "tfidf_naive_bayes/varredura_max_features.csv")
    d["rem"] = {a: pd.read_csv(c) for a, c in [("Naive Bayes", RES / "tfidf_naive_bayes/remover_termos_de_fonte.csv"),
                                               ("Regressão Logística", RES / "tfidf_algoritmos/remover_termos_de_fonte_lr.csv"),
                                               ("SVM linear", RES / "tfidf_algoritmos/remover_termos_de_fonte_svm.csv")]}
    d["stop"] = pd.read_csv(RES / "tfidf_stopwords/stopwords.csv")
    d["curvas"] = pd.read_csv(RES / "curvas_aprendizado/curvas_aprendizado.csv")
    d["base"] = {b["titulo"]: b for b in gg.ler_blocos(RES / "tfidf_naive_bayes/baseline_relatorio.txt")}
    d["loso_nb"] = gg.ler_blocos(RES / "tfidf_naive_bayes/ablacao_leave_one_source_out.txt")
    d["loso_rf"] = gg.ler_blocos(RES / "atributos_linguisticos/ablacao_leave_one_source_out.txt")
    d["attr"] = {b["titulo"]: b for b in gg.ler_blocos(RES / "atributos_linguisticos/classificadores_relatorio.txt")}
    d["vocab"] = gg.ler_blocos(RES / "tfidf_naive_bayes/controle_vocab_compartilhado.txt")
    d["vocab_loso"] = gg.ler_blocos(RES / "tfidf_naive_bayes/ablacao_leave_one_source_out_vocab_compartilhado.txt")
    d["ordem"] = gg.ler_blocos(RES / "tfidf_naive_bayes/controle_ordem_palavras_embaralhada.txt")
    d["peso"] = [b for b in gg.ler_blocos(RES / "tfidf_naive_bayes/teste_peso_b2w_menor.txt") if b["titulo"].startswith("Peso")]
    d["fala"] = [b for b in gg.ler_blocos(RES / "tfidf_naive_bayes/experimento_fala_informal.txt") if b["fontes"]]
    d["b2w"] = gg.ler_subblocos(RES / "tfidf_naive_bayes/experimento_b2w_idade_real.txt")
    d["dg"] = gg.ler_subblocos(RES / "tfidf_naive_bayes/experimento_dg_idade_real.txt")
    d["smoke"] = (RES / "transformer_bert-base-portuguese-cased/relatorio_smoke.txt").read_text()
    c = RES / "sem_essay_br/sem_essay_br.csv"
    d["sem_essay"] = pd.read_csv(c) if c.exists() else None
    c = RES / "sem_essay_br/reducao_essay_br.csv"
    d["reducao"] = pd.read_csv(c) if c.exists() else None
    c = RES / "sem_essay_br/reducao_essay_br_composicao.csv"
    d["reducao_comp"] = pd.read_csv(c) if c.exists() else None
    return d


def loso_excluidas(blocos):
    """{fonte: (acerto com a fonte no treino, acerto com ela fora)}"""
    ctrl = next(b for b in blocos if b["titulo"].startswith("CONTROLE"))["fontes"]
    out = {}
    for f in FONTES:
        b = next((b for b in blocos if b["titulo"] == f"SEM '{f}' NO TREINO"), None)
        if b:
            out[f] = (ctrl[f], b["fontes"][f])
    return out


# ============================== conteúdo ==============================

def capa(d):
    story.append(Spacer(1, 5 * cm))
    story.append(Paragraph("TextAge-PT", S["capa_t"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Classificação de menoridade a partir de texto em português", S["capa_s"]))
    story.append(Spacer(1, 1.2 * cm))
    story.append(Paragraph("<b>Relatório completo de método, experimentos e resultados</b><br/>"
                           "para acompanhamento do orientador", S["capa_s"]))
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("Leonardo Girardi Leal<br/>Orientador: Prof. Aldo Marcelo Paim", S["capa_s"]))
    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph(f"Versão de {date.today().strftime('%d/%m/%Y')}", S["capa_s"]))
    story.append(PageBreak())


def sumario():
    story.append(Paragraph("Sumário", ParagraphStyle("titulo_sumario", parent=S["h1"])))
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle("toc0", fontName="DJ-B", fontSize=9.5, leading=14, leftIndent=0, firstLineIndent=0),
        ParagraphStyle("toc1", fontName="DJ", fontSize=8.8, leading=12, leftIndent=14, firstLineIndent=0),
    ]
    story.append(toc)
    story.append(PageBreak())


def secao_introducao(d):
    h1("1. Sobre este relatório")
    p("Este documento reúne <b>tudo o que foi feito no TextAge-PT até aqui</b>: como o conjunto de dados foi "
      "construído, cada decisão de método (com a justificativa e, quando existe, a referência que a sustenta), "
      "todos os experimentos rodados, seus resultados e a interpretação de cada um. O objetivo é que o orientador "
      "consiga auditar o trabalho inteiro sem precisar abrir o código.")
    p("<b>A pergunta do trabalho.</b> É possível classificar se o autor de um texto em português é menor "
      "(&lt; 18 anos) ou maior de idade? E, mais importante: quando um modelo acerta, ele está reconhecendo "
      "<b>idade</b> ou apenas reconhecendo <b>de qual fonte o texto veio</b>?")
    h2("1.1 Como ler os números")
    bullets([
        "<b>Validação × teste.</b> Todos os experimentos de exploração usam só a partição de <b>validação</b>. "
        "O <b>teste</b> fica reservado para a avaliação final e só aparece nos dois relatórios de modelo "
        "principal (baseline e atributos), para não contaminar a avaliação com escolhas feitas olhando o teste.",
        "<b>F1 macro</b>: média do F1 das duas classes; como as classes estão ~50/50, fica muito próximo da acurácia.",
        "<b>LOSO (<i>leave-one-source-out</i>)</b>: treina o modelo <b>sem</b> uma fonte inteira e mede o acerto "
        "<b>nessa fonte</b>. É o teste central do trabalho: se o modelo aprendeu idade, deveria acertar textos de "
        "uma fonte nova; se aprendeu a fonte, erra. Como quase todas as fontes são de uma classe só, um acerto "
        "abaixo de 0,5 significa que o modelo atribui à maioria dos textos da fonte nova a classe <b>errada</b>.",
        "<b>Cores nos gráficos</b>: laranja = menor de idade, azul = maior, cinza = fonte mista. Nos gráficos de "
        "algoritmos, cada algoritmo tem sempre a mesma cor.",
        "<b>Seed</b>: todas as amostragens aleatórias usam seed 42, então todo resultado é reproduzível.",
    ])
    h2("1.2 Linha do tempo resumida")
    tabela([
        ["Data", "Etapa"],
        ["03/05/2026", "Setup inicial: coleta, limpeza e exploração (4 fontes)"],
        ["09/08/2026", "Pipeline de limpeza e split sem vazamento de dados; filtro de idioma desativado após auditoria"],
        ["13/08/2026", "Atributos linguísticos (39) e texto só com tokens para o modelo (pedido do orientador)"],
        ["08/09/2026", "Baseline TF-IDF + Naive Bayes, ablação leave-one-source-out, scripts de transformer"],
        ["18/09/2026", "Filtro de comprimento unificado (3–100 tokens reais); menores reais do B2W recuperados; testes de controle"],
        ["22/09/2026", "Novas fontes (C-ORAL-BRASIL, Discurso &amp; Gramática) e rebalanceamento fonte/classe (pedido do orientador)"],
        ["23/09/2026", "Pedidos do orientador: tratamento de fonte, justificativa dos 50k features, outros algoritmos, stopwords; "
                       "curvas de aprendizado; gráficos de todos os experimentos; este relatório"],
    ], [1, 5], "Histórico do projeto (a partir do log do git).")


def secao_ferramentas(d):
    h1("2. Ferramentas e ambiente")
    p("Todo o trabalho é feito em Python, com scripts independentes por etapa (um script por experimento), "
      "versionados em git. Abaixo, todas as ferramentas usadas, com a versão instalada no ambiente onde os "
      "resultados deste relatório foram gerados.")
    import importlib.metadata as m

    def v(pkg):
        try:
            return m.version(pkg)
        except Exception:
            return "n/d"
    tabela([
        ["Ferramenta", "Versão", "Para que foi usada"],
        ["Python", sys.version.split()[0], "Linguagem de todo o projeto"],
        ["pandas", v("pandas"), "Manipulação dos dados tabulares (leitura, junção, filtros, amostragem)"],
        ["NumPy", v("numpy"), "Operações numéricas"],
        ["PyArrow", v("pyarrow"), "Leitura/escrita dos arquivos .parquet"],
        ["scikit-learn", v("scikit-learn"), "TF-IDF, Naive Bayes, Regressão Logística, SVM linear, Random Forest, "
                                             "chi², métricas (acurácia, F1, ROC-AUC)"],
        ["SciPy", v("scipy"), "Matrizes esparsas (dependência do scikit-learn)"],
        ["spaCy + pt_core_news_sm", f"{v('spacy')} / {v('pt_core_news_sm')}", "Contagem de tokens reais (filtro 3–100), "
                                                                             "classes gramaticais e tempo verbal (atributos)"],
        ["NLTK", v("nltk"), "Lista de stopwords em português (teste de stopwords)"],
        ["pylangacq", v("pylangacq"), "Leitura das transcrições no formato CHAT (CHILDES-PT)"],
        ["pyspellchecker", v("pyspellchecker"), "Taxa de palavras fora do dicionário (atributo oov_rate)"],
        ["OpLexicon v3.0", "3.0", "Léxico de polaridade de sentimento em português (atributos de sentimento)"],
        ["langdetect", v("langdetect"), "Filtro de idioma, testado e desativado após auditoria (Seção 3.4)"],
        ["matplotlib", v("matplotlib"), "Todos os gráficos"],
        ["Pillow", v("Pillow"), "Montagem de imagens para revisão dos gráficos"],
        ["PyYAML", v("PyYAML"), "Leitura do arquivo central de configuração (configs/config.yaml)"],
        ["openpyxl", v("openpyxl"), "Tabela de métricas do dataset em .xlsx"],
        ["PyTorch", v("torch"), "Treino do transformer"],
        ["Hugging Face Transformers", v("transformers"), "BERTimbau: tokenizador, modelo e Trainer"],
        ["Hugging Face Accelerate / Datasets", f"{v('accelerate')} / {v('datasets')}", "Dependências do Trainer"],
        ["Google Colab (GPU T4)", "n/d", "Ambiente previsto para o treino completo do transformer"],
        ["ReportLab", v("reportlab"), "Geração deste PDF"],
        ["git", "n/d", "Versionamento de todo o código"],
    ], [2.2, 1.3, 5], "Ferramentas, versões e finalidade.")
    p(f"<b>Hardware.</b> Os experimentos clássicos rodaram em CPU (Linux via WSL2, {__import__('os').cpu_count()} "
      "núcleos lógicos, ~7 GB de RAM). O ambiente não tem GPU; o treino completo do transformer está previsto para o "
      "Google Colab (T4) ou para um notebook com RTX 3050 (4 GB).")
    p("<b>Reprodutibilidade.</b> Todas as configurações ficam em <font name='DJM'>configs/config.yaml</font>; cada "
      "experimento é um script em <font name='DJM'>scripts/</font> que lê "
      "<font name='DJM'>data/final/</font> e escreve em <font name='DJM'>outputs/results/&lt;experimento&gt;/</font>. "
      "Os gráficos são todos gerados por <font name='DJM'>scripts/exploratorio/gerar_graficos.py</font> e este relatório por "
      "<font name='DJM'>scripts/exploratorio/gerar_relatorio_pdf.py</font>, ambos a partir desses resultados. O Apêndice A lista "
      "script por script.")


def secao_dataset(d):
    prep, spl, lim = d["prep"], d["splits"], d["limpeza"]
    h1("3. Construção do conjunto de dados (passo a passo)")
    p("O pipeline tem sete etapas, cada uma num script separado. A saída de cada etapa é a entrada da próxima:")
    code("1. src/collection/collect_*.py          coleta, uma fonte por script  -> data/processed/*.csv\n"
         "2. src/exploration/build_and_explore.py junta as fontes, limpa, rotula,\n"
         "                                        extrai 39 atributos          -> data/final/textage_pt_prepared.parquet\n"
         "3. src/cleaning/clean_text.py           (chamado pelo passo 2) limpeza de ruído, filtro 3-100 tokens\n"
         "4. src/features/extract_features.py     (chamado pelo passo 2) atributos linguísticos\n"
         "5. src/modeling/split_data.py           texto para o modelo + divisão 70/15/15 -> textage_pt_{train,val,test}.csv\n"
         "6. src/features/evaluate_features.py    correlações dos atributos (diagnóstico)\n"
         "7. scripts/{artigo,exploratorio}/*.py   experimentos -> outputs/results/")

    h2("3.1 Fontes")
    p("São seis fontes públicas. A escolha buscou cobrir as duas classes com gêneros textuais e modalidades "
      "(fala × escrita) diferentes. Depois do pedido do orientador de 22/09, buscou também garantir que a classe “maior” "
      "tivesse mais de uma fonte.")
    cont = prep.groupby(["source", "underage"]).size().unstack(fill_value=0)
    info = {
        "CHILDES-PT": ("fala infantil transcrita (CHAT)", "idade em meses no arquivo, por criança", "MacWhinney (2000)"),
        "Essay-BR": ("redação dissertativa modelo ENEM (escrita)", "sem idade; o corpus declara autores do ensino médio → menor (presumido)", "Marinho et al. (2022)"),
        "Redações do 5º ano": ("redação escolar (escrita)", "sem idade; 5º ano → idade fixa 10 anos → menor", "Kaggle (portuguese-narrative-essays)"),
        "B2W-Reviews": ("review de produto (escrita)", "2018 − ano de nascimento, por avaliador", "Real et al. (2020)"),
        "C-ORAL-BRASIL": ("fala espontânea adulta", "faixa etária por falante (M = menor; A–D = maior)", "Raso et al. (2012)"),
        "Discurso & Gramática": ("fala e escrita do mesmo informante", "idade exata por informante (6–42 anos)", "Grupo D&amp;G / UFF"),
    }
    linhas = [["Fonte", "Tipo de texto", "Como a idade é obtida", "Menor", "Maior", "Total", "Referência"]]
    for f in FONTES:
        m_, M_ = int(cont.loc[f].get(True, 0)), int(cont.loc[f].get(False, 0))
        linhas.append([f.replace("&", "&amp;"), info[f][0], info[f][1], milhar(m_), milhar(M_), milhar(m_ + M_), info[f][2]])
    tot_m, tot_M = int(prep["underage"].sum()), int((~prep["underage"]).sum())
    linhas.append(["<b>Total</b>", "", "", f"<b>{milhar(tot_m)}</b>", f"<b>{milhar(tot_M)}</b>",
                   f"<b>{milhar(tot_m + tot_M)}</b>", ""])
    tabela(linhas, [1.5, 1.6, 2.2, 0.8, 0.8, 0.95, 1.4], "Fontes, obtenção da idade e composição final (textos por classe).")
    fig(PLOTS / "dataset/01_textos_por_fonte_e_classe.png", "Textos por fonte e classe no dataset final.")

    h2("3.2 Coleta e rebalanceamento")
    p("Cada fonte tem um script de coleta que produz o mesmo formato de saída (colunas <font name='DJM'>text, "
      "underage, age, source, language</font>). Três correções/decisões importantes aconteceram nessa etapa:")
    bullets([
        "<b>Menores reais no B2W (18/09).</b> Até então todo o B2W era rotulado como maior “por definição da fonte”, "
        "e quem tinha idade calculada &lt; 18 era descartado. Uma auditoria mostrou que eram avaliadores reais de "
        "15–17 anos. Eles passaram a ser mantidos e rotulados pela idade real. É um dos dois únicos lugares do "
        "dataset onde a idade varia dentro do mesmo gênero textual.",
        "<b>Novas fontes adultas (22/09, pedido do orientador).</b> A classe “maior” só tinha o B2W, então era "
        "impossível separar “ser adulto” de “escrever review”. Entraram C-ORAL-BRASIL (fala adulta) e Discurso "
        "&amp; Gramática (fala e escrita, 6–42 anos, contribui para as duas classes).",
        "<b>Rebalanceamento (22/09, pedido do orientador).</b> O B2W chegou a ser 52,7% do dataset. Foram aplicados "
        "tetos por amostragem aleatória (seed 42): B2W 70 mil → 37 mil (os menores reais nunca são cortados), "
        "Essay-BR 69 mil → 30 mil, CHILDES-PT 33,5 mil → 27 mil (antes do filtro de tokens). Resultado: ~50/50 entre "
        "as classes e nenhuma fonte com mais de 65% da própria classe.",
    ])

    h2("3.3 Rotulagem (menor × maior)")
    p("O rótulo é <font name='DJM'>underage = idade &lt; 18</font>, seguindo o Estatuto da Criança e do "
      "Adolescente (Lei nº 8.069/1990). Isso difere do TextAge original (Cheekati et al., 2024), que usa 13 anos "
      "(COPPA, EUA). Quando a fonte não tem idade individual (Essay-BR, Redações do 5º ano), o rótulo vem da "
      "natureza da fonte: alunos do ensino médio no Essay-BR e do 5º ano do ensino fundamental nas Redações. "
      "No C-ORAL-BRASIL, vem da faixa etária do falante; falantes "
      "com faixa desconhecida são descartados.")
    caixa("Como o Essay-BR foi coletado", COLETA_ESSAY.format(secao="6.15"))
    fig(PLOTS / "dataset/03_idades.png", "Distribuição de idade nas fontes com idade anotada. A linha marca o corte de 18 anos.")

    h2("3.4 Limpeza")
    p("Implementada em <font name='DJM'>src/cleaning/clean_text.py</font>, seguindo a seção de metodologia do "
      "artigo. Passos, na ordem:")
    bullets([
        "<b>Ruído:</b> remove marcações do formato CHAT, URLs, emojis, pontuação repetida (3+ vezes vira 1) e "
        "caracteres fora do alfabeto português. Maiúsculas são mantidas (os modelos cased usam essa informação).",
        "<b>Comprimento:</b> mantém textos com <b>3 a 100 tokens reais</b>, contados pelo tokenizador do spaCy "
        "(sem contar pontuação). O mínimo 3 vem do TextAge; o máximo 100 foi calibrado em "
        "<font name='DJM'>scripts/exploratorio/testar_limiar_tokens.py</font>, que comparou 100 × 120: a diferença era de ~720 "
        "textos no total (14 no CHILDES-PT), então ficou o valor mais simples. Desde 18/09 (pedido do orientador) "
        "esse é o critério único do pipeline inteiro.",
        "<b>Idioma: não aplicado.</b> O filtro com langdetect foi testado e desativado depois de uma auditoria "
        "manual de 200 textos descartados (50 por fonte): nenhum era de fato em outro idioma. O langdetect errava "
        "com CAIXA ALTA, “kkkkk” e fala infantil. Como as fontes já são português por construção, filtrar só "
        "jogaria dado bom fora.",
        "<b>Validação de idade:</b> descarta idade ausente onde ela é obrigatória, negativa ou acima de 110 anos.",
        "<b>Duplicatas:</b> textos idênticos na mesma fonte são removidos.",
    ])
    tabela([
        ["Etapa", "Textos"],
        ["Coletados (após rebalanceamento)", milhar(lim["inicial"])],
        ["Após limpeza de ruído", milhar(lim["apos_limpeza_ruido"])],
        ["Após filtro de comprimento (3–100 tokens)", milhar(lim["apos_filtro_comprimento"])],
        ["Após filtro de idioma (desativado)", milhar(lim["apos_filtro_idioma"])],
        ["Após validação de idade", milhar(lim["apos_validacao_idade"])],
        [f"Após remover duplicatas (−{lim['duplicatas_removidas']})", milhar(lim["final"])],
    ], [3, 1], "Quantos textos sobram em cada etapa da limpeza (relatorio_limpeza.json).")

    h2("3.5 Texto para o modelo")
    p("A pedido do orientador (13/08: “trabalhar exclusivamente com tokens”), os arquivos de modelagem têm duas "
      "colunas de texto:")
    bullets([
        "<font name='DJM'>text</font>: texto natural, com pontuação. Usada pelos <b>transformers</b>, que foram "
        "pré-treinados em texto natural.",
        "<font name='DJM'>text_model</font>: sem pontuação, emojis e marcas de risada (“kkk”, “rs”, “haha”). "
        "Usada pelo <b>TF-IDF</b>. Exemplo real: “Excelente aparelho. Super recomendo ele.Adorei o design” → "
        "“Excelente aparelho Super recomendo ele Adorei o design”.",
    ])
    p(f"O filtro de 3–100 tokens é reaplicado sobre <font name='DJM'>text_model</font>, porque tirar pontuação "
      f"pode encurtar o texto. Isso remove mais {milhar(len(prep) - len(spl))} textos, e o conjunto de modelagem "
      f"fica com <b>{milhar(len(spl))}</b> textos.")

    h2("3.6 Divisão treino / validação / teste: por que 70/15/15")
    p("A divisão é feita em <font name='DJM'>src/modeling/split_data.py</font> com dois cuidados:")
    bullets([
        "<b>Agrupada por autor/documento/sessão</b> (<font name='DJM'>group_id</font>): todas as frases de uma mesma "
        "redação, todas as falas de uma mesma sessão do CHILDES ou de um mesmo informante ficam na mesma partição. "
        "Sem isso, o modelo poderia memorizar o estilo de um autor no treino e reencontrá-lo no teste. Esse vazamento de "
        "dados é uma das causas mais comuns de resultado inflado em aprendizado de máquina (Kapoor &amp; Narayanan, "
        "2023).",
        "<b>Estratificada pela classe</b>: a proporção menor/maior é a mesma nas três partições.",
    ])
    n_grupos = spl["group_id"].nunique()
    vaz = int((spl.groupby("group_id")["split"].nunique() > 1).sum())
    prop = spl["split"].value_counts(normalize=True)
    frac_m = spl.groupby("split")["underage"].mean()
    tabela([
        ["Partição", "Textos", "% do total", "% menor"],
        *[[n, milhar((spl["split"] == k).sum()), pct(prop[k]), pct(frac_m[k])]
          for k, n in [("train", "Treino"), ("val", "Validação"), ("test", "Teste")]],
        ["Grupos (autores/documentos/sessões)", milhar(n_grupos), "", ""],
        ["Grupos que aparecem em mais de uma partição", str(vaz), "", ""],
    ], [2.5, 1, 1, 1], "Proporções obtidas e verificação de vazamento.")
    p("<b>Por que 70/15/15</b> (e não 80/10/10, 75/12,5/12,5 ou 60/20/20):")
    se = lambda n: math.sqrt(0.9 * 0.1 / n)  # noqa: E731
    n_val = int((spl["split"] == "val").sum())
    n10 = int(len(spl) * 0.10)
    cur = d["curvas"]
    nb = cur[(cur["features"] == "tfidf") & (cur["algoritmo"] == "Naive Bayes")].set_index("fracao")["acc_val"]
    lr = cur[(cur["features"] == "tfidf") & (cur["algoritmo"] == "Regressão Logística")].set_index("fracao")["acc_val"]
    bullets([
        "<b>Três partições, não duas.</b> Validação serve para escolher configurações e testar hipóteses; o teste "
        "só é olhado no fim. Com duas partições, toda escolha feita olhando o resultado “vaza” para a avaliação "
        "final (Hastie, Tibshirani &amp; Friedman, 2009, cap. 7).",
        f"<b>15% é suficiente para medir com precisão.</b> Com {milhar(n_val)} textos na validação e acurácia em "
        f"torno de 0,90, o erro-padrão da acurácia é √(0,9·0,1/n) = {f2(se(n_val), 4)}, ou seja, um intervalo de "
        f"95% de <b>±{f2(1.96 * se(n_val) * 100)} ponto percentual</b>. Com 10% ({milhar(n10)} textos) seria "
        f"±{f2(1.96 * se(n10) * 100)} pp. Todas as diferenças que o relatório interpreta são bem maiores que isso.",
        f"<b>Mais treino renderia pouco.</b> A curva de aprendizado (Seção 6.5) mostra que dobrar o treino de 50% para "
        f"100% dele muda a acurácia do Naive Bayes de {f2(nb.get(0.5), 3)} para {f2(nb.get(1.0), 3)} e a da "
        f"Regressão Logística de {f2(lr.get(0.5), 3)} para {f2(lr.get(1.0), 3)}. Passar de 70% para 80% do dataset "
        "(+14% de treino) traria ganho ainda menor e reduziria a precisão da avaliação.",
        "<b>Grupos inteiros.</b> Como grupos não são quebrados, 70/15/15 é uma meta: grupos são alocados até o total "
        "de textos chegar perto da proporção. O resultado ficou exatamente em 70/15/15 (tabela acima).",
        "<b>Convenção da área.</b> 70/15/15 é uma divisão usual em PLN quando há dados suficientes, e é a mesma "
        "proporção prevista no artigo desde o início (Seção “Divisão dos Dados”).",
    ])
    caixa("Observação", "O pedido mencionava 75/15/15, mas essa soma dá 105%. A divisão usada em todo o projeto "
                        "(config.yaml, artigo e dados) é 70/15/15.")

    h2("3.7 Exploração do dataset")
    fig(PLOTS / "dataset/02_comprimento.png", "Comprimento dos textos por classe e por fonte (cor = classe da fonte).")
    p("Os textos são curtos (mediana de 13 palavras no treino). As fontes diferem bastante em comprimento: redações "
      "(Essay-BR, Redações 5º) são longas, fala transcrita (CHILDES, C-ORAL) é curta. Isso já sugere que "
      "características da fonte podem se confundir com características da classe.")
    fig(PLOTS / "dataset/04_palavras_caracteristicas.png",
        "Palavras mais características de cada classe (log-odds suavizado; Monroe, Colaresi &amp; Quinn, 2008).")
    caixa("Interpretação", "As palavras mais associadas aos menores são temas de redação (sociedade, constituição, "
          "desigualdade), e as mais associadas aos maiores são vocabulário de review (recebi, entrega, produto). "
          "Na superfície, a separação entre as classes acompanha o assunto de cada fonte. As seções seguintes "
          "investigam esse efeito.")


def secao_atributos(d):
    h1("4. Atributos linguísticos")
    p(f"Além do TF-IDF, o projeto extrai <b>{len(FEATURE_COLUMNS)} atributos</b> que descrevem <b>como</b> a pessoa "
      "escreve, não <b>quais</b> palavras usa (<font name='DJM'>src/features/extract_features.py</font>). A "
      "hipótese era que medidas agregadas seriam menos associadas à fonte do que o vocabulário.")
    tabela([
        ["Grupo", "Atributos", "Fundamentação"],
        ["Superfície/estilo", "uppercase_ratio, is_all_caps, exclamation_rate, question_rate, elongation_count, "
                              "laughter_marker, emoji_count", "Nguyen et al. (2013); Rangel &amp; Rosso (2013). "
                                                              "laughter_marker é heurística sem citação acadêmica"],
        ["Tamanho/legibilidade", "n_chars, n_words, n_sentences, avg_word_length, avg_sentence_length, "
                                 "avg_syllables_per_word, flesch_reading_ease_pt, flesch_kincaid_grade_pt, long_word_ratio",
         "DuBay (2004); Martins et al. (1996) para o Flesch em português; Gunning (1952); Pentel (2015)"],
        ["Diversidade lexical", "type_token_ratio, hapax_ratio", "Medidas clássicas de diversidade lexical"],
        ["Pronomes e palavras funcionais", "first/second/third_person_ratio, article_ratio, preposition_ratio, "
                                           "conjunction_ratio, negation_ratio", "Pennebaker &amp; Stone (2003); Schler et al. (2006)"],
        ["Registro", "intensifier_ratio, diminutive_ratio, comma_rate, semicolon_colon_rate",
         "Biber (1988). diminutive_ratio é heurística"],
        ["Erros e sentimento", "oov_rate, sentiment_polarity_mean, sentiment_coverage_ratio",
         "Rangel &amp; Rosso (2013); OpLexicon (Souza &amp; Vieira, 2012)"],
        ["Classe gramatical e tempo verbal", "noun/verb/adj/adv_ratio, past/present/future_tense_ratio",
         "Biber (1988); Pennebaker &amp; Stone (2003)"],
    ], [1.3, 3.2, 2.2], "Os 39 atributos, agrupados, e de onde vem cada um.")
    p("<b>Correção de bug documentada:</b> o índice de Flesch estava com o intercepto do inglês (206,835); foi "
      "corrigido para 248,835, a adaptação para o português de Martins et al. (1996).")
    fig(PLOTS / "dataset/05_atributos_por_classe.png", "Média de seis atributos por classe.")
    fig(PLOTS / "dataset/06_atributos_por_fonte.png",
        "Os mesmos atributos por fonte. A cor indica a classe da fonte.")
    caixa("Interpretação", "Por classe, os atributos parecem separar menores de maiores (por exemplo, frases mais "
          "longas nos menores). Por fonte, observa-se que essa diferença depende de quais fontes compõem cada classe: "
          "Essay-BR e CHILDES-PT são ambas “menor”, mas são opostas em comprimento de frase: uma é redação e a outra "
          "é fala de criança.")
    h2("4.1 Correlação com a idade real, dentro de cada fonte")
    p("Para medir se um atributo reflete idade (e não fonte), a correlação é calculada <b>dentro</b> de cada fonte "
      "que tem idade variável. Ali a fonte é constante, então ela não pode explicar a correlação "
      "(<font name='DJM'>src/features/evaluate_features.py</font>; abordagem de seleção por filtro de Guyon &amp; "
      "Elisseeff, 2003).")
    fig(PLOTS / "dataset/07_correlacao_idade_por_fonte.png",
        "Correlação de Pearson de cada atributo com a idade real, dentro de CHILDES-PT, B2W-Reviews e Discurso &amp; Gramática.")
    caixa("Interpretação", "No CHILDES-PT (0–9 anos) há correlações fortes (comprimento, r ≈ 0,44): crianças "
          "pequenas falam frases mais curtas, o que reflete o desenvolvimento da linguagem. No B2W (adultos) quase nada passa de "
          "|r| = 0,08, e a hipótese de Pennebaker &amp; Stone (2003) sobre tempo verbal não se confirma. No Discurso "
          "&amp; Gramática (6–42 anos) aparecem correlações moderadas (~0,15–0,19). Com a fonte fixa, há sinal de "
          "idade, porém fraco.")
    fig(PLOTS / "dataset/08_matriz_correlacao_atributos.png",
        "Correlação entre os atributos (redundância). Pares com |r| alto carregam a mesma informação.", largura=0.85)
    fig(PLOTS / "dataset/09_correlacao_classe.png",
        "Correlação de cada atributo com a classe no dataset inteiro (vermelho = mais em menores).", largura=0.7)


def secao_protocolo():
    h1("5. Protocolo de avaliação")
    bullets([
        "<b>Métrica principal:</b> F1 macro na validação (classes ~50/50).",
        "<b>Teste de generalização entre fontes (LOSO):</b> para cada uma das 6 fontes, treina sem ela e mede o "
        "acerto nela. Relatado por fonte e como média das 6. É uma forma de avaliar generalização para um "
        "“domínio” não visto (Gulrajani &amp; Lopez-Paz, 2021) e de detectar aprendizado por atalho, isto é, quando o "
        "modelo aprende uma pista fácil correlacionada com o rótulo em vez do fenômeno (Geirhos et al., 2020).",
        "<b>Detectabilidade da fonte:</b> acurácia balanceada de um classificador que tenta prever a <b>fonte</b> "
        "(6 classes; acaso = 1/6 ≈ 0,167). Usada no tratamento de termos de fonte.",
        "<b>ROC-AUC:</b> nos experimentos de uma fonte só com classes muito desbalanceadas (B2W), em que a acurácia "
        "engana.",
    ])
    caixa("Por que o LOSO é o teste central", "Num dataset em que cada fonte é (quase) de uma classe só, acertar a "
          "classe e acertar a fonte produzem o mesmo F1. Por isso, o F1 geral não distingue as duas situações. "
          "Retirar uma fonte inteira do treino permite verificar se o modelo reconhece idade em textos de uma origem "
          "que não viu.")


def secao_experimentos(d):
    h1("6. Experimentos")
    p("Cada experimento segue o mesmo formato: <b>pergunta</b>, <b>método</b> (com o script), <b>resultado</b> "
      "(tabela e gráfico) e <b>interpretação</b>. Todos usam treino e validação.")

    # 6.1 baseline
    b = d["base"]
    h2("6.1 Baseline: TF-IDF + Naive Bayes")
    p("<b>Pergunta:</b> qual o desempenho de um classificador clássico e simples? <b>Método</b> "
      "(<font name='DJM'>src/modeling/train_baseline.py</font>): TF-IDF (Salton &amp; Buckley, 1988) sobre "
      "<font name='DJM'>text_model</font> com unigramas e bigramas e vocabulário de 50.000 termos, e Naive Bayes "
      "multinomial (McCallum &amp; Nigam, 1998).")
    tabela([["Partição", "Acurácia", "F1 macro"],
            ["Validação", f2(b["VALIDAÇÃO"]["extras"]["Acurácia"], 4), f2(b["VALIDAÇÃO"]["extras"]["F1 macro"], 4)],
            ["Teste", f2(b["TESTE"]["extras"]["Acurácia"], 4), f2(b["TESTE"]["extras"]["F1 macro"], 4)]],
           [2, 1, 1], "Baseline TF-IDF + Naive Bayes.")
    fig(PLOTS / "baseline_tfidf_nb/matriz_confusao.png", "Matrizes de confusão do baseline (validação e teste).", 0.8)
    fig(PLOTS / "baseline_tfidf_nb/acerto_por_fonte.png", "Acerto do baseline em cada fonte (todas no treino).", 0.8)
    caixa("Interpretação", "O F1 geral é de ~0,89. O acerto por fonte, porém, mostra que na fonte mista (D&amp;G), "
          "a única em que a idade varia com a fonte fixa, o modelo fica em 0,54, próximo do acaso.")

    # 6.2 LOSO NB
    ex = loso_excluidas(d["loso_nb"])
    h2("6.2 Leave-one-source-out no baseline")
    p("<b>Pergunta:</b> o baseline reconhece idade em uma fonte que não viu no treino? <b>Método</b> "
      "(<font name='DJM'>scripts/exploratorio/ablacao_leave_one_source_out.py</font>): 6 rodadas, cada uma sem uma fonte no treino.")
    tabela([["Fonte", "Acerto com ela no treino", "Acerto com ela fora do treino"]] +
           [[f.replace("&", "&amp;"), f2(c), f"<b>{f2(e)}</b>"] for f, (c, e) in ex.items()] +
           [["<b>Média</b>", f2(np.mean([c for c, _ in ex.values()])), f"<b>{f2(np.mean([e for _, e in ex.values()]))}</b>"]],
           [2, 1.5, 1.5], "LOSO do baseline TF-IDF + Naive Bayes.")
    fig(PLOTS / "loso_tfidf_nb/queda_fonte_excluida.png", "Acerto de cada fonte com ela no treino (azul) e fora dele (laranja).", 0.85)
    fig(PLOTS / "loso_tfidf_nb/heatmap_acerto_por_fonte.png",
        "Acerto em todas as fontes para cada fonte excluída. O contorno marca a fonte que saiu do treino.", 0.85)
    caixa("Interpretação", "O acerto cai de forma acentuada quando a fonte sai do treino: Essay-BR vai de 0,99 para "
          "0,01 e B2W de 0,98 para 0,17. Isso indica que o modelo se apoia em características da fonte, e não em "
          "características associadas à idade. Esse confundimento entre fonte e classe é o achado central do trabalho.")

    # 6.3 atributos
    a = d["attr"]
    exr = loso_excluidas(d["loso_rf"])
    h2("6.3 Atributos linguísticos + Regressão Logística e Random Forest")
    p("<b>Pergunta:</b> a dependência da fonte vem do TF-IDF (vocabulário)? Atributos agregados reduziriam essa dependência? <b>Método</b> "
      "(<font name='DJM'>src/modeling/train_classifiers_features.py</font> e "
      "<font name='DJM'>scripts/exploratorio/ablacao_leave_one_source_out_atributos.py</font>): os 39 atributos com Regressão "
      "Logística (padronizada) e Random Forest (Breiman, 2001; 300 árvores), mais o mesmo LOSO.")
    tabela([["Modelo", "Acurácia val.", "F1 val.", "Acurácia teste", "F1 teste"],
            ["Regressão Logística", f2(a["LOGREG — VALIDAÇÃO"]["extras"]["Acurácia"], 4), f2(a["LOGREG — VALIDAÇÃO"]["extras"]["F1 macro"], 4),
             f2(a["LOGREG — TESTE"]["extras"]["Acurácia"], 4), f2(a["LOGREG — TESTE"]["extras"]["F1 macro"], 4)],
            ["Random Forest", f2(a["RANDOM FOREST — VALIDAÇÃO"]["extras"]["Acurácia"], 4), f2(a["RANDOM FOREST — VALIDAÇÃO"]["extras"]["F1 macro"], 4),
             f2(a["RANDOM FOREST — TESTE"]["extras"]["Acurácia"], 4), f2(a["RANDOM FOREST — TESTE"]["extras"]["F1 macro"], 4)]],
           [2, 1, 1, 1, 1], "Classificadores sobre os 39 atributos linguísticos.")
    fig(PLOTS / "atributos_classificadores/atributos_mais_importantes.png", "Atributos mais importantes em cada modelo.")
    tabela([["Fonte excluída", "TF-IDF + NB", "Atributos + RF"]] +
           [[f.replace("&", "&amp;"), f2(ex[f][1]), f2(exr[f][1])] for f in FONTES] +
           [["<b>Média</b>", f2(np.mean([ex[f][1] for f in FONTES])), f2(np.mean([exr[f][1] for f in FONTES]))]],
           [2, 1, 1], "Acerto na fonte excluída: TF-IDF × atributos.")
    fig(PLOTS / "loso_atributos_rf/queda_fonte_excluida.png", "LOSO do Random Forest nos atributos.", 0.85)
    caixa("Interpretação", "O Random Forest chega a F1 ~0,87, mas no LOSO cai tanto quanto o TF-IDF, ou mais (B2W "
          "0,06, C-ORAL 0,07). A dependência da fonte, portanto, não se restringe ao vocabulário: os atributos de "
          "estilo também a capturam.")

    # 6.4 algoritmos
    alg = d["alg"]
    h2("6.4 Outros algoritmos sobre TF-IDF (pedido do orientador)")
    p("<b>Pergunta:</b> um algoritmo diferente generaliza melhor? <b>Método</b> "
      "(<font name='DJM'>scripts/exploratorio/comparar_algoritmos_tfidf.py</font>): mesmo TF-IDF de 50 mil termos com Naive Bayes, "
      "Regressão Logística, SVM linear (Joachims, 1998) e Random Forest (100 árvores), cada um com o LOSO completo.")
    tabela([["Algoritmo", "F1 (todas no treino)", "LOSO médio"] + [CURTO[f].replace("&", "&amp;") for f in FONTES]] +
           [[i, f2(r["f1_val"], 3), f"<b>{f2(r['loso_media'])}</b>"] + [f2(r[f"loso_{f}"]) for f in FONTES]
            for i, r in alg.iterrows()],
           [1.7, 1.1, 0.9] + [0.7] * 6, "Algoritmos sobre TF-IDF: F1 e acerto na fonte excluída.")
    fig(PLOTS / "comparacao_algoritmos_tfidf/f1_vs_loso.png", "F1 com todas as fontes × acerto em fonte fora do treino.", 0.9)
    caixa("Interpretação", f"Os quatro têm F1 entre {f2(alg['f1_val'].min())} e {f2(alg['f1_val'].max())}. No LOSO, o "
          f"melhor (SVM, {f2(alg.loc['SVM linear', 'loso_media'])}) continua abaixo de 0,5. "
          "Como o resultado varia pouco entre algoritmos, a limitação parece estar na composição dos dados.")

    # 6.5 curvas
    cur = d["curvas"]
    h2("6.5 Curvas de aprendizado (como cada algoritmo se comporta)")
    p("<b>Pergunta:</b> como cada algoritmo aprende, se há sobreajuste ao treino e se mais dados ajudariam? Modelos clássicos "
      "não treinam por épocas, então não têm “loss de treino” ao longo do tempo; o equivalente é treinar com "
      "frações crescentes do treino (2% a 100%) e comparar o desempenho no treino e na validação "
      "(<font name='DJM'>scripts/exploratorio/curvas_aprendizado.py</font>).")
    ult = cur[cur["fracao"] == 1.0]
    tabela([["Features", "Algoritmo", "Acurácia treino", "Acurácia val.", "Distância", "Log-loss val."]] +
           [[r["features"].replace("tfidf", "TF-IDF"), r["algoritmo"], f2(r["acc_treino"], 3), f2(r["acc_val"], 3),
             f2(r["acc_treino"] - r["acc_val"], 3), f2(r["logloss_val"], 3)] for _, r in ult.iterrows()],
           [1, 1.8, 1, 1, 0.9, 1], "Com 100% do treino. Distância grande indica sobreajuste.")
    fig(PLOTS / "curvas_aprendizado/tfidf_acc.png", "Curvas de aprendizado (acurácia), TF-IDF.")
    fig(PLOTS / "curvas_aprendizado/tfidf_comparacao_validacao.png", "Acurácia na validação por tamanho do treino, TF-IDF.", 0.75)
    fig(PLOTS / "curvas_aprendizado/atributos_acc.png", "Curvas de aprendizado (acurácia), atributos linguísticos.", 0.75)
    caixa("Interpretação", "O Random Forest atinge acurácia ~1,0 no treino nas duas representações, sinal de "
          "sobreajuste. A Regressão Logística nos atributos tem treino e validação praticamente iguais, o que "
          "sugere um modelo simples demais para esses atributos. No TF-IDF a validação ainda sobe com 100% do "
          "treino, mas devagar; mais dados tenderiam a dar ganho pequeno, e esse ganho não trataria o problema do LOSO.")

    # 6.6 max_features
    mf = d["mf"]
    r50 = mf[mf["max_features"].astype(str) == "50000"].iloc[0]
    rsem = mf[mf["max_features"].astype(str) == "sem teto"].iloc[0]
    txt = (RES / "tfidf_naive_bayes/varredura_max_features.txt").read_text()
    h2("6.6 Por que 50.000 features no TF-IDF (pedido do orientador)")
    p("<b>Pergunta:</b> de onde vem o 50.000 e o que acontece com outros valores? <b>Método</b> "
      "(<font name='DJM'>scripts/artigo/testar_max_features_tfidf.py</font>): de 500 termos até sem teto, medindo F1, "
      "LOSO e a cobertura (que % das ocorrências de palavras do treino cai dentro do vocabulário).")
    tabela([["max_features", "Cobertura", "F1 val.", "LOSO médio"]] +
           [[str(r["max_features"]).replace("sem teto", f"sem teto ({milhar(r['vocab'])})"), pct(r["cobertura"]),
             f2(r["f1_val"], 4), f2(r["loso_media"], 3)] for _, r in mf.iterrows()],
           [1.6, 1, 1, 1], "Varredura do tamanho do vocabulário (TF-IDF + NB).")
    fig(PLOTS / "varredura_max_features/desempenho_e_cobertura.png", "F1, LOSO e cobertura por tamanho de vocabulário.")
    hapax = pt_num(txt.split("dos quais")[1].split("aparecem")[0].strip()) if "dos quais" in txt else ""
    caixa("Interpretação", f"50.000 foi originalmente um valor convencional, não ajustado. Agora ele tem justificativa: "
          f"o vocabulário completo tem {milhar(rsem['vocab'])} termos, mas {hapax} aparecem uma única vez (lei de "
          f"Zipf). Os 50 mil mais frequentes cobrem {pct(r50['cobertura'])} das ocorrências, e o F1 já está no platô "
          f"({f2(r50['f1_val'], 3)} contra {f2(rsem['f1_val'], 3)} sem teto). Observou-se também que, quanto maior o "
          f"vocabulário, pior o LOSO ({f2(mf['loso_media'].iloc[0])} com 500 termos, {f2(rsem['loso_media'])} sem "
          "teto), o que sugere que os termos raros ajudam a memorizar a fonte. Valores entre 10 e 20 mil seriam "
          "igualmente defensáveis.")

    # 6.7 vocab compartilhado
    orig = next(b for b in d["vocab"] if b["titulo"].startswith("ORIGINAL"))
    ctrl = next(b for b in d["vocab"] if b["titulo"].startswith("CONTROLE"))
    h2("6.7 Controle: vocabulário só com termos presentes em ≥ 2 fontes")
    p("<b>Pergunta (sugerida pelo orientador):</b> retirar os termos exclusivos de cada fonte reduz a dependência da fonte? "
      "<b>Método</b> (<font name='DJM'>scripts/artigo/testar_tfidf_vocab_compartilhado.py</font> e a versão LOSO): mantém "
      "só termos que aparecem em pelo menos 2 fontes.")
    tabela([["", "Acurácia geral"] + [CURTO[f].replace("&", "&amp;") for f in FONTES],
            ["Vocabulário livre", f2(orig["acc"], 3)] + [f2(orig["fontes"][f]) for f in FONTES],
            ["Só termos em ≥ 2 fontes", f2(ctrl["acc"], 3)] + [f2(ctrl["fontes"][f]) for f in FONTES]],
           [1.8, 1] + [0.8] * 6, "Vocabulário compartilhado (todas as fontes no treino).")
    fig(PLOTS / "vocab_compartilhado/loso.png", "LOSO com vocabulário livre × compartilhado.", 0.8)
    caixa("Interpretação", "Os resultados quase não mudam, nem no geral nem no LOSO. A informação de fonte não "
          "parece estar concentrada em palavras exclusivas de cada fonte, e sim no uso das palavras comuns a todas.")

    # 6.8 remoção de termos de fonte
    rem = d["rem"]
    h2("6.8 Tratamento para a fonte ficar menos detectável (pedido do orientador)")
    p("<b>Pergunta:</b> é possível reduzir a informação de fonte disponível ao modelo sem perder o sinal de idade? <b>Método</b> "
      "(<font name='DJM'>scripts/artigo/testar_remover_termos_de_fonte.py</font>): ordena os 50 mil termos pela associação "
      "com a fonte (chi²; Yang &amp; Pedersen, 1997) e remove de 0% a 90% dos mais associados. Duas ordenações: "
      "<b>intra-classe</b> (o que distingue fontes da mesma classe, por exemplo CHILDES × Essay-BR, o que atinge a fonte "
      "sem atingir diretamente a idade) e <b>geral</b>. Em cada nível mede F1 de idade, detectabilidade da fonte e LOSO. "
      "Rodado com Naive Bayes, Regressão Logística e SVM.")
    linhas = [["% removido"] + [f"{a}: F1 / fonte / LOSO" for a in rem]]
    for pct_ in [0, 10, 25, 50, 75, 90]:
        lin = [f"{pct_}%"]
        for a, df in rem.items():
            r = df[(df["variante"] == "intra-classe") & (df["pct_removido"] == pct_)].iloc[0]
            lin.append(f"{f2(r['f1_idade'])} / {f2(r['detect_fonte'])} / {f2(r['loso_media'])}")
        linhas.append(lin)
    tabela(linhas, [0.8, 1.6, 1.6, 1.6], "Ranking intra-classe. Fonte = acurácia balanceada prevendo a fonte (acaso 0,167).")
    fig(PLOTS / "remover_termos_de_fonte/comparacao_algoritmos.png", "Remoção de termos de fonte: três algoritmos, três métricas.")
    fig(PLOTS / "remover_termos_de_fonte/curvas_nb.png", "Naive Bayes: ranking intra-classe e geral.")
    caixa("Interpretação", "A fonte só fica indetectável (perto de 1/6) quando ~90% dos termos já foram removidos, e "
          "nesse ponto o F1 de idade está perto do acaso (~0,5). O LOSO não melhora. O valor de 0,26 da Regressão "
          "Logística a 90% decorre de um efeito colateral: com pouca informação, ela tende a prever “menor” e acerta "
          "a Redações do 5º ano, que é toda menor. Nesta representação, não foi possível reduzir a informação de fonte "
          "sem reduzir, na mesma medida, a informação de idade.")

    # 6.9 stopwords
    st = d["stop"]
    h2("6.9 Remoção de stopwords (pedido do orientador)")
    p("<b>Pergunta:</b> tirar preposições, artigos e palavras muito repetidas ajuda? A pontuação já era removida em "
      "<font name='DJM'>text_model</font> (Seção 3.5). <b>Método</b> (<font name='DJM'>scripts/artigo/testar_stopwords.py</font>): "
      "lista agressiva = união das listas de português do NLTK (Bird, Klein &amp; Loper, 2009) e do spaCy, 500 "
      "palavras. Quatro variantes × quatro algoritmos, com F1 e LOSO.")
    info = (RES / "tfidf_stopwords/stopwords.txt").read_text().split("Efeito no texto (treino):")[1].split("f1_val")[0]
    ef = [l.strip() for l in info.strip().splitlines() if l.strip()]
    tabela([["Variante", "Efeito no texto (treino)"]] + [[e.split(":")[0], pt_num(e.split(":", 1)[1])] for e in ef],
           [1, 4], "O que cada variante faz com o texto.")
    tabela([["Antes (text_model)", "Sem stopwords", "Só stopwords"],
            ["Produto excelente e de ótima qualidade Entrega super rápida",
             "produto excelente ótima qualidade entrega super rápida", "e de"],
            ["porque cê é escrota mesmo", "cê escrota", "porque é mesmo"],
            ["Apesar da mestiçagem do povo observa se ainda fortes traços de intolerãncia religiosa…",
             "apesar mestiçagem observa fortes traços intolerãncia religiosa…", "da do povo se ainda de…"]],
           [2, 2, 1.3], "Exemplos reais da validação (B2W, C-ORAL, Essay-BR).")
    nomes = {"original": "Original", "sem_stopwords": "Sem stopwords", "sem_stop_maxdf": "Sem stopwords + max_df 0,05",
             "so_stopwords": "Só stopwords"}
    algos = list(dict.fromkeys(st["algoritmo"]))
    tabela([["Variante"] + [f"{a}<br/>F1 / LOSO" for a in algos]] +
           [[nomes[v]] + [f"{f2(r['f1_val'])} / {f2(r['loso_media'])}" for _, r in st[st["variante"] == v].iterrows()]
            for v in nomes],
           [1.8, 1, 1, 1, 1], "F1 e LOSO médio por variante e algoritmo.")
    fig(PLOTS / "stopwords/f1_e_loso.png", "Stopwords: F1 e LOSO por variante e algoritmo.")
    caixa("Interpretação", "Tirar 500 stopwords reduz os textos à metade e o F1 cai só ~0,01–0,02 (o IDF já dava peso "
          "baixo a elas). O LOSO não muda. O corte extra de termos frequentes (max_df) não fez efeito: depois das "
          "stopwords, quase nenhum termo aparece em mais de 5% dos textos curtos. Na variante “só stopwords”, sem "
          "palavras de conteúdo, o modelo ainda acerta 77–80%, o que indica que as palavras funcionais também "
          "carregam informação de fonte, em linha com a literatura de estilometria (Argamon et al., 2009).")

    # 6.10 ordem embaralhada
    o = d["ordem"]
    oo = next(b for b in o if b["titulo"].startswith("ORIGINAL"))
    oe = next(b for b in o if b["titulo"].startswith("EMBARALHADO"))
    h2("6.10 Controle: ordem das palavras embaralhada")
    p("<b>Pergunta:</b> o sinal vem de quais palavras aparecem ou da ordem delas? <b>Método</b> "
      "(<font name='DJM'>scripts/artigo/testar_ordem_palavras_embaralhada.py</font>): embaralha as palavras de cada texto "
      "(seed 42) e treina de novo.")
    tabela([["", "Acurácia"], ["Ordem original", f2(oo["acc"], 4)], ["Ordem embaralhada", f2(oe["acc"], 4)],
            ["Diferença", f2(oe["acc"] - oo["acc"], 4)]], [2, 1], "Ordem original × embaralhada.")
    fig(PLOTS / "ordem_palavras_embaralhada/acerto_por_fonte.png", "Acerto por fonte com a ordem original e embaralhada.", 0.85)
    caixa("Interpretação", "A acurácia quase não muda. O modelo depende de quais palavras aparecem, e não da ordem "
          "delas, o que é compatível com o reconhecimento de fonte e assunto.")

    # 6.11/6.12 idade real
    def tab_idade(sub, nome):
        ms = ["Acurácia", "F1 macro", "Recall menor", "Recall maior", "ROC-AUC"]
        tabela([["Treino"] + ms] + [[t.replace("---", "").strip()[:45]] + [f2(m.get(x), 3) for x in ms] for t, m in sub],
               [2.2, 0.8, 0.8, 0.9, 0.9, 0.8], f"{nome}: sinal de idade dentro de uma única fonte.")
    h2("6.11 Idade real dentro do B2W-Reviews")
    p("<b>Pergunta:</b> existe sinal de idade quando a fonte não muda? No B2W a idade varia dentro do mesmo gênero "
      "textual. <b>Método</b> (<font name='DJM'>scripts/artigo/experimento_b2w_idade_real.py</font>): TF-IDF + NB só com B2W, "
      "com a distribuição natural (99% maior) e com o treino balanceado por subamostragem.")
    tab_idade(d["b2w"], "B2W-Reviews")
    fig(PLOTS / "b2w_idade_real/metricas.png", "B2W: métricas com treino natural e balanceado.", 0.8)
    caixa("Interpretação", "Com a distribuição natural, o modelo prevê sempre “maior”. Com treino balanceado, chega a "
          "ROC-AUC ~0,68, o que indica um sinal de idade fraco. A validação tem só 44 menores do B2W, então esses "
          "números têm margem de erro grande (cerca de ±14 pontos na recall).")
    h2("6.12 Idade real dentro do Discurso & Gramática")
    p("<b>Mesma pergunta</b> na outra fonte com idade variável e fonte fixa "
      "(<font name='DJM'>scripts/artigo/experimento_dg_idade_real.py</font>).")
    tab_idade(d["dg"], "Discurso &amp; Gramática")
    fig(PLOTS / "dg_idade_real/metricas.png", "Discurso &amp; Gramática: treino natural e balanceado.", 0.8)
    caixa("Interpretação", "Com treino balanceado, F1 ~0,61 e ROC-AUC ~0,69, de novo um sinal modesto. As duas fontes "
          "com idade variável apontam na mesma direção: com a fonte fixa, a idade é detectável, mas o sinal é bem mais "
          "fraco que o da fonte.")

    # 6.13 peso
    pe = d["peso"]
    h2("6.13 Mais peso aos menores reais do B2W")
    p("<b>Pergunta:</b> dar peso maior aos 251 menores reais do B2W no treino geral aumenta o uso de sinal de idade? "
      "<b>Método</b> (<font name='DJM'>scripts/exploratorio/testar_peso_b2w_menor.py</font>): peso de 1× a 100× para esses exemplos.")
    tabela([["Peso", "Acurácia geral", "Recall B2W menor (n=44)", "Recall B2W maior"]] +
           [[b["titulo"].split()[1], f2(b["acc"], 4), f2(b["extras"].get("B2W menor"), 3), f2(b["extras"].get("B2W maior"), 3)]
            for b in pe], [1, 1, 1.4, 1.2], "Efeito do peso amostral.")
    fig(PLOTS / "peso_b2w_menor/metricas_por_peso.png", "Métricas por peso dado aos menores do B2W.", 0.7)
    caixa("Interpretação", "A recall dos menores do B2W sobe pouco (0,07 → 0,16), e o ganho vem acompanhado de "
          "perda nos maiores do B2W e na acurácia geral.")

    # 6.14 fala
    fa = d["fala"]
    h2("6.14 Isolando a modalidade: só fala espontânea")
    p("<b>Pergunta (proposta neste trabalho):</b> CHILDES-PT (crianças) e C-ORAL-BRASIL (adultos) são as duas fontes de "
      "fala. Comparando fala com fala, o modelo generaliza melhor? <b>Método</b> "
      "(<font name='DJM'>scripts/exploratorio/experimento_fala_informal.py</font>): treina só com C-ORAL e testa no CHILDES "
      "(não visto no treino), com e sem balancear o C-ORAL (que é 98% adulto).")
    nomes_f = ["Só C-ORAL, desbalanceado", "Só C-ORAL, balanceado (285 + 285)", "CHILDES + C-ORAL (referência)"]
    tabela([["Treino", "Acerto CHILDES-PT", "Acerto C-ORAL-BRASIL"]] +
           [[nomes_f[i] if i < 3 else b["titulo"], f2(b["fontes"].get("CHILDES-PT"), 3), f2(b["fontes"].get("C-ORAL-BRASIL"), 3)]
            for i, b in enumerate(fa)], [2.4, 1, 1], "Só fala espontânea.")
    fig(PLOTS / "fala_informal/acerto_por_cenario.png", "Acerto no CHILDES e no C-ORAL em cada cenário.", 0.8)
    caixa("Interpretação", f"Com o treino balanceado, o acerto no CHILDES (fora do treino) sobe para "
          f"{f2(fa[1]['fontes']['CHILDES-PT'])} (contra {f2(ex['CHILDES-PT'][1])} no LOSO geral). Controlar a modalidade "
          "ajuda, mas o resultado ainda fica perto do acaso e vem de apenas 570 textos de treino.")


    # 6.15 sem Essay-BR
    if d["sem_essay"] is not None:
        h2("6.15 O Essay-BR prejudica a generalização?")
        secao_sem_essay(d)

    # 6.16 redução gradual do Essay-BR
    if d.get("reducao") is not None:
        h2("6.16 Redução gradual do Essay-BR")
        secao_reducao_essay(d)

    # 6.17 transformer
    h2("6.17 Transformer (BERTimbau): teste de pipeline")
    p("<b>Situação:</b> só um <i>smoke test</i> foi rodado, para validar o pipeline "
      "(<font name='DJM'>src/modeling/train_transformer_local.py</font>): BERTimbau (Souza, Nogueira &amp; Lotufo, "
      "2020), baseado em BERT (Devlin et al., 2019), com 2.000 textos de treino, 1 época, em CPU.")
    val = d["smoke"].split("=== VALIDAÇÃO ===")[1].split("===")[0]
    tst = d["smoke"].split("=== TESTE ===")[1]
    get = lambda s, k: float(s.split(f"'{k}': ")[1].split(",")[0])  # noqa: E731
    tabela([["", "Acurácia", "F1 macro"],
            ["Validação (500 textos)", f2(get(val, "eval_accuracy"), 3), f2(get(val, "eval_f1_macro"), 3)],
            ["Teste (completo)", f2(get(tst, "test_accuracy"), 3), f2(get(tst, "test_f1_macro"), 3)]],
           [2, 1, 1], "Smoke test do BERTimbau (2 mil textos, 1 época).")
    caixa("Interpretação", "Mesmo com 2,4% do treino e 1 época, o BERTimbau supera o baseline no teste. Ainda não "
          "se sabe como ele se comporta no LOSO; esse é o principal experimento pendente (Seção 10).")


def secao_sem_essay(d, ref_coleta="Seção 3.3"):
    """Teste sem o Essay-BR: usado na Seção 6.15 do relatório completo e no relatório avulso."""
    se = d["sem_essay"]
    p("<b>Teste exploratório: o dataset principal não foi alterado.</b> As variantes abaixo são montadas só "
      "dentro do script, e todos os outros experimentos continuam usando o dataset com o Essay-BR.")
    p(f"<b>Motivação:</b> o rótulo “menor” do Essay-BR é presumido ({ref_coleta}), e ele é a fonte que mais pesa na "
      "classe “menor” (~30 mil de ~60 mil textos) e a de pior LOSO (0,01). <b>Método</b> "
      "(<font name='DJM'>scripts/exploratorio/testar_sem_essay_br.py</font>): mede o LOSO das <b>outras 5 fontes</b> em cinco "
      "variantes do treino. O F1 é medido na validação sem as linhas do Essay-BR, igual para todas.")
    bullets([
        "<b>Com Essay-BR</b>: o treino atual.",
        "<b>Sem Essay-BR, corte no B2W</b> (comparação principal): tira o Essay-BR e corta só adultos do B2W, por "
        "amostragem aleatória (seed 42), até as classes ficarem 50/50. Os menores reais do B2W, o C-ORAL-BRASIL e "
        "o Discurso &amp; Gramática ficam inteiros. O balanceamento é feito uma vez e o LOSO roda sobre esse "
        "conjunto, como no dataset atual.",
        "<b>Rebalanceado por rodada</b> (com e sem Essay-BR): controle. Tirar uma fonte do treino também muda a "
        "proporção das classes; aqui a classe mais numerosa é subamostrada para 50/50 em cada rodada do LOSO, o "
        "que separa o efeito do Essay-BR do efeito da proporção.",
        "<b>Sem Essay-BR</b>, sem balancear: referência (treino com 34% de menores).",
    ])
    tabela([["Treino", "Textos", "Menor", "Maior", "Composição"],
            ["Com Essay-BR", "84.257", "42.367", "41.890", "B2W 25.449; Essay-BR 21.141; C-ORAL 14.915; CHILDES 14.459; D&amp;G 5.152; Redações 3.141"],
            ["Sem Essay-BR, corte no B2W", "42.452", "21.226", "21.226",
             "C-ORAL 14.915; CHILDES 14.459; D&amp;G 5.152; B2W 4.785 (4.534 adultos + 251 menores); Redações 3.141"]],
           [1.6, 0.7, 0.7, 0.7, 3.6], "Composição do treino na comparação principal.")
    p("Sem o Essay-BR, a classe “menor” tem 21.226 textos no treino. Para igualar, os adultos do B2W caem de "
      "25.198 para 4.534. Com isso, o CHILDES-PT passa a ser 68% da classe “menor” e o C-ORAL-BRASIL 69% da classe "
      "“maior”.")
    nomes = {"com_essay": "Com Essay-BR", "sem_essay_corte_b2w": "Sem Essay-BR, corte no B2W",
             "com_essay_balanceado": "Com Essay-BR, rebalanceado por rodada",
             "sem_essay": "Sem Essay-BR", "sem_essay_balanceado": "Sem Essay-BR, rebalanceado por rodada"}
    vs = [v for v in nomes if v in set(se["variante"])]
    algos = list(dict.fromkeys(se["algoritmo"]))
    tabela([["Variante"] + [f"{a}<br/>F1 / LOSO" for a in algos]] +
           [[nomes[v]] + [f"{f2(r['f1_val_sem_essay'])} / {f2(r['loso_media'])}"
                          for _, r in se[se["variante"] == v].iterrows()] for v in vs],
           [2, 1, 1, 1, 1], "F1 (validação sem Essay-BR) e LOSO médio das outras 5 fontes.")
    fontes5 = [c.replace("loso_", "") for c in se.columns if c.startswith("loso_") and c != "loso_media"]
    for alg in ["Naive Bayes", "SVM linear"]:
        dd = se[se["algoritmo"] == alg].set_index("variante")
        tabela([["Variante"] + [CURTO[f].replace("&", "&amp;") for f in fontes5]] +
               [[nomes[v]] + [f2(dd.loc[v, f"loso_{f}"]) for f in fontes5] for v in vs],
               [2] + [0.8] * len(fontes5), f"{alg}: acerto em cada fonte quando ela fica fora do treino.")
    fig(PLOTS / "sem_essay_br/f1_e_loso.png", "F1 e LOSO médio com e sem Essay-BR, com e sem rebalanceamento.")
    fig(PLOTS / "sem_essay_br/loso_por_fonte.png", "Acerto na fonte excluída, por variante (Naive Bayes e SVM).")
    caixa("Interpretação", INTERP_SEM_ESSAY)


def secao_reducao_essay(d):
    """Seção 6.16: curva de redução do Essay-BR."""
    red, comp = d["reducao"], d["reducao_comp"]
    p("<b>Teste exploratório: o dataset principal não foi alterado.</b>")
    p("<b>Pergunta:</b> existe uma quantidade intermediária de Essay-BR que reduza a dependência da fonte sem deixar "
      "a classe “menor” concentrada no CHILDES-PT? <b>Método</b> "
      "(<font name='DJM'>scripts/exploratorio/testar_reducao_essay_br.py</font>): mantém 0, 2.500, 5.000, 10.000, 15.000 ou todos "
      "os textos do Essay-BR no treino (amostragem aleatória, seed 42) e, em cada nível, corta só adultos do B2W até "
      "as classes ficarem 50/50, como na comparação principal da Seção 6.15. O LOSO das outras 5 fontes roda sobre "
      "cada conjunto, sem rebalancear por rodada.")
    nome_f = lambda f: CURTO.get(f, f).replace("&", "&amp;")  # noqa: E731
    tabela([["Essay-BR no treino", "Textos", "Adultos do B2W", "Fonte dominante nos menores",
             "Fonte dominante nos maiores"]] +
           [[milhar(r["n_essay"]), milhar(r["textos"]), milhar(r["b2w_adultos"]),
             f"{nome_f(r['fonte_dominante_menor'])} ({pct(r['pct_dominante_menor'], 0)})",
             f"{nome_f(r['fonte_dominante_maior'])} ({pct(r['pct_dominante_maior'], 0)})"] for _, r in comp.iterrows()],
           [1.2, 1, 1.1, 1.6, 1.6], "Composição do treino em cada nível de Essay-BR.")
    algos = list(dict.fromkeys(red["algoritmo"]))
    niveis = sorted(red["n_essay"].unique())
    tabela([["Essay-BR no treino"] + [f"{a}<br/>LOSO médio" for a in algos] + ["F1 (SVM)"]] +
           [[milhar(n)] + [f2(red[(red["n_essay"] == n) & (red["algoritmo"] == a)]["loso_media"].iloc[0]) for a in algos]
            + [f2(red[(red["n_essay"] == n) & (red["algoritmo"] == "SVM linear")]["f1_val_sem_essay"].iloc[0])]
            for n in niveis],
           [1.2, 1, 1, 1, 1, 0.8], "LOSO médio das outras 5 fontes e F1 por nível de Essay-BR.")
    fontes5 = [c.replace("loso_", "") for c in red.columns if c.startswith("loso_") and c != "loso_media"]
    sv = red[red["algoritmo"] == "SVM linear"].set_index("n_essay")
    tabela([["Essay-BR no treino"] + [nome_f(f) for f in fontes5]] +
           [[milhar(n)] + [f2(sv.loc[n, f"loso_{f}"]) for f in fontes5] for n in niveis],
           [1.2] + [0.9] * len(fontes5), "SVM linear: acerto em cada fonte fora do treino, por nível de Essay-BR.")
    fig(PLOTS / "sem_essay_br/reducao_essay_br.png",
        "LOSO médio por quantidade de Essay-BR (esquerda) e acerto por fonte no SVM (direita).")
    caixa("Resultado", "Não aparece um ponto intermediário vantajoso: o LOSO médio melhora de forma quase contínua "
          "conforme o Essay-BR diminui, em todos os algoritmos (SVM de 0,42 com todos os textos para 0,49 sem nenhum; "
          "Naive Bayes de 0,28 para 0,41), com F1 estável em ~0,87–0,88. O ganho se concentra no B2W (SVM: 0,41 → "
          "0,76), enquanto o CHILDES-PT varia no sentido oposto (0,30 → 0,23) e Redações do 5º ano, D&amp;G e "
          "C-ORAL-BRASIL quase não mudam. Uma ressalva de desenho: para manter 50/50, o número de adultos do B2W "
          "acompanha o de Essay-BR (4,5 mil a 25 mil), então a curva mede as duas mudanças juntas nas rodadas em "
          "que o B2W está no treino.")


def secao_discussao_essay(d):
    """Seção 7: a leitura deste trabalho sobre o Essay-BR, deixada em aberto."""
    h1("7. Discussão em aberto: o papel do Essay-BR")
    p("Esta seção registra a minha leitura dos testes das Seções 6.15 e 6.16. Ela não fecha uma decisão: a escolha "
      "sobre o Essay-BR fica para ser discutida com o orientador, e o dataset principal segue inalterado até lá.")
    h2("7.1 Cada combinação de classe e modalidade tem um gênero só")
    tabela([["", "Fala", "Escrita"],
            ["<b>Menor</b>", "CHILDES-PT (crianças de 0 a 9 anos)", "Essay-BR (redação ENEM) e Redações do 5º ano"],
            ["<b>Maior</b>", "C-ORAL-BRASIL (conversa adulta)", "B2W-Reviews (review de produto)"]],
           [0.8, 2.4, 2.8], "Gênero textual por classe e modalidade. O Discurso &amp; Gramática é a exceção, mas é pequeno.")
    p("Olhando o dataset desse jeito, percebo que cada célula tem um gênero exclusivo. Quando o LOSO retira o B2W, "
      "não sobra nenhum exemplo de escrita adulta no treino, e o modelo precisa classificar reviews sem nunca ter "
      "visto um adulto escrevendo. Minha interpretação da curva de redução é que o Essay-BR não cria esse problema, "
      "mas reforça a associação “texto escrito = menor”: quanto menos Essay-BR, mais fraca ela fica, e é por isso que "
      "o ganho aparece quase todo no B2W.")
    h2("7.2 O que o LOSO está medindo aqui")
    p("Neste dataset, retirar uma fonte equivale a retirar um gênero inteiro de uma classe. Por isso, entendo que o "
      "LOSO baixo mistura duas coisas: o modelo não ter aprendido idade e o modelo não conseguir extrapolar para um "
      "gênero que nunca viu naquela classe. A segunda é uma exigência difícil para qualquer modelo. Um LOSO que "
      "isolasse só a primeira exigiria pelo menos duas fontes por célula da tabela acima, o que o dataset atual não tem.")
    h2("7.3 Retirar o Essay-BR muda a tarefa")
    p("O Essay-BR é a única fonte grande de adolescentes, ainda que com idade presumida. Sem ele, a classe “menor” "
      "passa a ser formada quase só por crianças de 0 a 10 anos (CHILDES-PT e Redações do 5º ano), e o problema se "
      "aproxima de “criança × adulto”. A pergunta do trabalho, com o corte do ECA, é sobretudo a faixa de 13 a 17 "
      "anos contra 18 ou mais, e essa faixa ficaria praticamente sem dados. Vejo aqui uma troca:")
    bullets([
        "<b>Com o Essay-BR</b>: a tarefa é a pretendida, mas com rótulo presumido e um gênero preso à classe.",
        "<b>Sem o Essay-BR</b>: a generalização melhora um pouco, mas a tarefa se torna outra, mais fácil.",
    ])
    h2("7.4 Caminhos possíveis")
    bullets([
        "<b>(a) Manter o Essay-BR</b> e assumir a limitação no texto, usando o teste de redução como medida de quanto "
        "ele pesa.",
        "<b>(b) Separar as tarefas</b>: reportar “criança × adulto” (sem Essay-BR) e “menor × maior” (com Essay-BR) "
        "como dois recortes, explicitando o que cada um mede.",
        "<b>(c) Tratar os testes dentro de uma fonte</b> (B2W e D&amp;G, ROC-AUC ~0,68–0,69) como a evidência principal "
        "sobre idade, por serem os únicos em que fonte e gênero ficam fixos, e usar o LOSO como diagnóstico da "
        "dependência da fonte.",
        "<b>(d) Buscar adolescentes em um gênero que também tenha adultos</b>, o que resolveria a estrutura da Seção "
        "7.1. As tentativas até aqui esbarraram em acesso (Iboruna exige cadastro) ou em volume e data (PEUL, 1980).",
    ])
    caixa("Em aberto", "Tendo a achar que uma combinação de (a) e (c) seria a mais defensável, porque não descarta o "
          "único dado de adolescentes disponível e apoia a conclusão sobre idade nos testes mais controlados. Mas "
          "isso ainda não está decidido: quero discutir com o orientador se a tarefa deve continuar sendo “menor × "
          "maior” com as limitações descritas, se vale reportar os dois recortes, ou se é o caso de insistir em uma "
          "fonte de adolescentes com idade verificada antes de fechar o dataset.")


def secao_sintese(d):
    h1("8. Síntese: o que funciona e o que não funciona")
    tabela([
        ["Estratégia", "Resultado", "Veredito"],
        ["Trocar o algoritmo (NB, Reg. Logística, SVM, RF)", "F1 ~0,89–0,91; LOSO 0,23–0,37", "Não resolve"],
        ["Trocar a representação (TF-IDF → 39 atributos)", "F1 0,78–0,87; LOSO igual ou pior", "Não resolve"],
        ["Ajustar o vocabulário (500 → sem teto)", "Vocabulário maior piora o LOSO", "Não resolve"],
        ["Só termos em ≥ 2 fontes", "Quase nenhuma mudança", "Não resolve"],
        ["Remover termos ligados à fonte (chi²)", "Fonte some só quando a idade some junto", "Não resolve"],
        ["Remover stopwords", "F1 −0,01; LOSO igual", "Não resolve"],
        ["Mais peso aos contra-exemplos (B2W menor)", "Ganho nos menores do B2W com perda nos maiores", "Não resolve"],
        ["Idade variando dentro da mesma fonte (B2W, D&amp;G)", "ROC-AUC ~0,68–0,69", "Indica sinal de idade, fraco"],
        ["Mesma modalidade (só fala)", "CHILDES fora do treino: 0,17 → 0,47", "Melhora parcial"],
        ["Retirar o Essay-BR (rótulo presumido), cortando adultos do B2W para 50/50", "LOSO médio 0,27–0,42 → 0,31–0,49; "
         "melhora B2W, piora CHILDES e C-ORAL", "Melhora parcial"],
        ["Idem, com proporção igualada em cada rodada (controle)", "LOSO médio 0,35–0,48 → 0,47–0,61", "Maior melhora observada"],
        ["Reduzir o Essay-BR gradualmente (0 a 21 mil textos)", "LOSO melhora de forma contínua com menos Essay-BR; "
         "sem ponto intermediário vantajoso", "Em discussão (Seção 7)"],
        ["LOSO como parte da avaliação", "Mostra a dependência da fonte que o F1 geral não mostra", "Recomendado"],
    ], [2.6, 2.4, 1.2], "Resumo de todas as estratégias testadas.")
    caixa("Conclusão até aqui", "Com fontes em que cada uma é (quase) de uma classe só, nenhum dos modelos e "
          "tratamentos testados separou idade de fonte, e o F1 geral reflete em boa parte o reconhecimento da fonte. "
          "Para a construção de corpora de idade, os resultados indicam que cada fonte deveria ter autores das duas "
          "classes, no mesmo gênero e na mesma modalidade, com idade anotada por pessoa, e que o LOSO deveria fazer "
          "parte da avaliação. A maior melhora observada veio de retirar a fonte com rótulo presumido (Essay-BR), mas "
          "ela depende de como as classes são balanceadas e não elimina a dependência da fonte. Esses resultados "
          "documentam um limite metodológico relevante para trabalhos futuros.")


def secao_limitacoes():
    h1("9. Limitações conhecidas")
    bullets([
        "<b>Poucos contra-exemplos.</b> Os menores reais do B2W são 251 no treino e 44 na validação, então as métricas "
        "sobre eles têm margem de erro grande.",
        "<b>Rótulo presumido no Essay-BR.</b> O corpus foi coletado por web scraping de bancos de redação online "
        "e não tem idade, série ou escola por texto; a condição de aluno do ensino médio é declarada pelos autores do "
        "corpus, sem descrição de verificação (Seção 3.3). Alunos do 3º ano podem ter 18 anos, e o público desses "
        "sites pode incluir candidatos adultos, então parte dos textos rotulados como “menor” pode ser de maiores.",
        "<b>Rótulo por natureza da fonte.</b> Redações do 5º ano também não tem idade individual; o rótulo "
        "“menor” é inferido e a idade é fixada em 10 anos.",
        "<b>Idade por faixa no C-ORAL.</b> Só a faixa etária é conhecida, e só ~2% dos falantes são menores.",
        "<b>Legibilidade caseira.</b> Os índices de Flesch são aproximações. Existe ferramenta validada para o "
        "português (Coh-Metrix-Port / NILC-Metrix) que não foi integrada por custo de infraestrutura.",
        "<b>Atributos heurísticos.</b> laughter_marker e diminutive_ratio não têm estudo quantitativo que os ligue à "
        "idade.",
        "<b>Sem intervalos de confiança por experimento.</b> A precisão estimada da validação (±0,44 pp) cobre as "
        "comparações principais, mas diferenças pequenas (ex.: 0,01 no F1) não devem ser lidas como significativas.",
        "<b>Transformer ainda não avaliado de verdade</b> (só o smoke test).",
    ])


def secao_pendencias():
    h1("10. Pendências e próximos passos")
    bullets([
        "<b>Treino completo do BERTimbau</b> (84 mil textos, 3 épocas) na GPU (Colab T4 ou RTX 3050).",
        "<b>LOSO no transformer</b> (6 treinos): verifica se um modelo contextual também depende da fonte. É o "
        "principal experimento pendente.",
        "<b>Enviar o dataset ao orientador</b> (splits de treino, validação e teste + dicionário de colunas).",
        "Levar a síntese da Seção 8 para uma seção de “lições para construção de corpora de idade” no artigo.",
    ])


COLETA_ESSAY = ("Segundo os autores do corpus (Marinho, Anchiêta &amp; Moura, 2021; 2022), "
          "as redações foram extraídas por <i>web scraping</i> de dois sites públicos, Vestibular UOL e Educação UOL, "
          "onde usuários enviam redações no modelo do ENEM e recebem a correção de especialistas. O artigo afirma "
          "que os textos “were written by high school students”, mas não descreve como isso foi verificado, e o "
          "corpus não traz idade, série ou escola por redação. Por isso, o rótulo “menor” do Essay-BR é "
          "<b>presumido</b>: não há como garantir a idade de cada autor, e parte dos textos pode ser de alunos do "
          "3º ano com 18 anos ou de candidatos adultos. O efeito disso na generalização é testado na Seção {secao}.")

INTERP_SEM_ESSAY = (
    "<b>Comparação principal (mesmo protocolo do dataset atual).</b> Com o corte no B2W, o LOSO médio sobe em todos "
    "os algoritmos, mas pouco: Naive Bayes de 0,28 para 0,41, Regressão Logística de 0,35 para 0,42, SVM de 0,42 para "
    "0,49 e Random Forest de 0,27 para 0,31, com F1 igual ou um pouco maior (0,87–0,89). O ganho não é uniforme: "
    "B2W (0,17 → 0,74 no Naive Bayes), Redações do 5º ano (0,41 → 0,60) e D&amp;G (0,49 → 0,59) melhoram, enquanto "
    "CHILDES-PT (0,17 → 0,08) e C-ORAL-BRASIL (0,15 → 0,06) pioram. A piora tem causa identificável: sem o Essay-BR, "
    "o CHILDES é 68% da classe “menor” e o C-ORAL 69% da “maior”. Quando uma dessas fontes sai do treino, a classe "
    "dela fica com poucos exemplos, e o modelo passa a prever a outra classe. É o mesmo problema de fonte dominante "
    "na própria classe que motivou o rebalanceamento de 22/09, agora em outras fontes.<br/><br/>"
    "<b>Controle rebalanceado por rodada.</b> Quando a proporção das classes é igualada em cada rodada, o efeito "
    "do Essay-BR aparece isolado: sem ele, o LOSO médio vai de 0,39 para 0,61 (Naive Bayes), de 0,45 para 0,55 "
    "(Regressão Logística), de 0,48 para 0,58 (SVM) e de 0,35 para 0,47 (Random Forest), e o CHILDES-PT fica em "
    "0,54–0,64.<br/><br/>"
    "<b>Leitura.</b> Retirar o Essay-BR reduz a dependência da fonte, mas não resolve o problema: o LOSO médio fica "
    "entre 0,31 e 0,61 conforme o algoritmo e o balanceamento, e o C-ORAL continua perto de zero. Os resultados "
    "sugerem que, sem o Essay-BR, a classe “menor” precisaria de outras fontes para não depender de uma só, o que "
    "reforça a necessidade de fontes com as duas classes no mesmo gênero.")

REFERENCIAS = [
    "ARGAMON, S. et al. Automatically profiling the author of an anonymous text. <i>Communications of the ACM</i>, v. 52, n. 2, p. 119–123, 2009.",
    "BIBER, D. <i>Variation across speech and writing</i>. Cambridge: Cambridge University Press, 1988.",
    "BIRD, S.; KLEIN, E.; LOPER, E. <i>Natural Language Processing with Python</i>. Sebastopol: O'Reilly, 2009.",
    "BREIMAN, L. Random forests. <i>Machine Learning</i>, v. 45, n. 1, p. 5–32, 2001.",
    "CHEEKATI, S. et al. TextAge: a curated and diverse text dataset for age classification. arXiv:2406.16890, 2024.",
    "DEVLIN, J. et al. BERT: pre-training of deep bidirectional transformers for language understanding. In: <i>NAACL-HLT</i>, 2019. p. 4171–4186.",
    "DUBAY, W. H. <i>The principles of readability</i>. Costa Mesa: Impact Information, 2004.",
    "GEIRHOS, R. et al. Shortcut learning in deep neural networks. <i>Nature Machine Intelligence</i>, v. 2, p. 665–673, 2020.",
    "GRUPO DE ESTUDOS DISCURSO &amp; GRAMÁTICA. <i>Corpus D&amp;G</i>. Universidade Federal Fluminense. Disponível em: https://deg.uff.br/corpus-dg/.",
    "GULRAJANI, I.; LOPEZ-PAZ, D. In search of lost domain generalization. In: <i>ICLR</i>, 2021.",
    "GUNNING, R. <i>The technique of clear writing</i>. New York: McGraw-Hill, 1952.",
    "GUYON, I.; ELISSEEFF, A. An introduction to variable and feature selection. <i>Journal of Machine Learning Research</i>, v. 3, p. 1157–1182, 2003.",
    "HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. <i>The elements of statistical learning</i>. 2. ed. New York: Springer, 2009.",
    "JOACHIMS, T. Text categorization with support vector machines: learning with many relevant features. In: <i>ECML</i>, 1998. p. 137–142.",
    "KAPOOR, S.; NARAYANAN, A. Leakage and the reproducibility crisis in machine-learning-based science. <i>Patterns</i>, v. 4, n. 9, 100804, 2023.",
    "MACWHINNEY, B. <i>The CHILDES project: tools for analyzing talk</i>. 3. ed. Mahwah: Lawrence Erlbaum, 2000.",
    "MARTINS, T. B. F. et al. Readability formulas applied to textbooks in Brazilian Portuguese. <i>Notas do ICMC-USP</i>, São Carlos, 1996.",
    "MCCALLUM, A.; NIGAM, K. A comparison of event models for naive Bayes text classification. In: <i>AAAI-98 Workshop on Learning for Text Categorization</i>, 1998.",
    "MONROE, B. L.; COLARESI, M. P.; QUINN, K. M. Fightin' words: lexical feature selection and evaluation for identifying the content of political conflict. <i>Political Analysis</i>, v. 16, n. 4, p. 372–403, 2008.",
    "NGUYEN, D. et al. How old do you think I am? A study of language and age in Twitter. In: <i>ICWSM</i>, 2013. p. 439–448.",
    "PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. <i>Journal of Machine Learning Research</i>, v. 12, p. 2825–2830, 2011.",
    "PENNEBAKER, J. W.; STONE, L. D. Words of wisdom: language use over the life span. <i>Journal of Personality and Social Psychology</i>, v. 85, n. 2, p. 291–301, 2003.",
    "PENTEL, A. Automatic age detection using text readability features. In: <i>EDM Workshops</i>, 2015.",
    "RANGEL, F.; ROSSO, P. Use of language and author profiling: identification of gender and age. In: <i>NLPCS</i>, 2013.",
    "RASO, T.; MELLO, H.; MITTMANN, M. M. The C-ORAL-BRASIL I: reference corpus for spoken Brazilian Portuguese. In: <i>LREC</i>, 2012. p. 106–113.",
    "REAL, L.; OSHIRO, M.; MAFRA, A. <i>B2W-Reviews01</i>: an open product review corpus. 2020. Disponível em: https://github.com/b2wdigital/b2w-reviews01.",
    "SALTON, G.; BUCKLEY, C. Term-weighting approaches in automatic text retrieval. <i>Information Processing &amp; Management</i>, v. 24, n. 5, p. 513–523, 1988.",
    "SCHLER, J. et al. Effects of age and gender on blogging. In: <i>AAAI Spring Symposium on Computational Approaches to Analyzing Weblogs</i>, 2006. p. 199–205.",
    "SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: pretrained BERT models for Brazilian Portuguese. In: <i>BRACIS</i>. Cham: Springer, 2020. p. 403–417.",
    "SOUZA, M.; VIEIRA, R. Sentiment analysis on Twitter data for Portuguese language. In: <i>PROPOR</i>, 2012.",
    "WOLF, T. et al. Transformers: state-of-the-art natural language processing. In: <i>EMNLP: System Demonstrations</i>, 2020. p. 38–45.",
    "YANG, Y.; PEDERSEN, J. O. A comparative study on feature selection in text categorization. In: <i>ICML</i>, 1997. p. 412–420.",
    "MARINHO, J. C.; ANCHIÊTA, R. T.; MOURA, R. S. Essay-BR: a Brazilian corpus of essays. In: <i>Dataset Showcase Workshop, Simpósio Brasileiro de Banco de Dados (SBBD)</i>, 2021. arXiv:2105.09081.",
    "MARINHO, J.; ANCHIÊTA, R.; MOURA, R. Essay-BR: a Brazilian corpus to automatic essay scoring task. <i>Journal of Information and Data Management</i>, v. 13, n. 1, p. 65–76, 2022. Disponível em: https://github.com/lplnufpi/essay-br.",
    "BRASIL. Lei nº 8.069, de 13 de julho de 1990. Estatuto da Criança e do Adolescente.",
]


def secao_referencias():
    h1("Referências")
    for r in sorted(REFERENCIAS):
        story.append(Paragraph(r, S["ref"]))


def apendice():
    h1("Apêndice A. Scripts, resultados e gráficos")
    tabela([
        ["Seção", "Script", "Resultado (outputs/results/)", "Gráficos (outputs/plots/)"],
        ["3", "src/collection/collect_*.py, src/exploration/build_and_explore.py, src/cleaning/clean_text.py",
         "dataset/relatorio_limpeza.json", "dataset/01–04"],
        ["3.6", "src/modeling/split_data.py", "data/final/textage_pt_splits.csv", "n/d"],
        ["4", "src/features/extract_features.py, src/features/evaluate_features.py", "dataset/correlacao_*.csv", "dataset/05–09"],
        ["6.1", "src/modeling/train_baseline.py", "tfidf_naive_bayes/baseline_relatorio.txt", "baseline_tfidf_nb/"],
        ["6.2", "scripts/exploratorio/ablacao_leave_one_source_out.py", "tfidf_naive_bayes/ablacao_leave_one_source_out.txt", "loso_tfidf_nb/"],
        ["6.3", "src/modeling/train_classifiers_features.py, scripts/exploratorio/ablacao_leave_one_source_out_atributos.py",
         "atributos_linguisticos/", "atributos_classificadores/, loso_atributos_rf/"],
        ["6.4", "scripts/exploratorio/comparar_algoritmos_tfidf.py", "tfidf_algoritmos/comparacao_algoritmos.*", "comparacao_algoritmos_tfidf/"],
        ["6.5", "scripts/exploratorio/curvas_aprendizado.py", "curvas_aprendizado/", "curvas_aprendizado/"],
        ["6.6", "scripts/artigo/testar_max_features_tfidf.py\n(e scripts/exploratorio/testar_tfidf_sem_teto.py, histórico)",
         "tfidf_naive_bayes/varredura_max_features.*", "varredura_max_features/"],
        ["6.7", "scripts/artigo/testar_tfidf_vocab_compartilhado.py, scripts/exploratorio/ablacao_leave_one_source_out_vocab_compartilhado.py",
         "tfidf_naive_bayes/controle_vocab_compartilhado.txt, …_vocab_compartilhado.txt", "vocab_compartilhado/"],
        ["6.8", "scripts/artigo/testar_remover_termos_de_fonte.py [--modelo nb|lr|svm]",
         "tfidf_naive_bayes/remover_termos_de_fonte.*, tfidf_algoritmos/remover_termos_de_fonte_{lr,svm}.*", "remover_termos_de_fonte/"],
        ["6.9", "scripts/artigo/testar_stopwords.py", "tfidf_stopwords/stopwords.*", "stopwords/"],
        ["6.10", "scripts/artigo/testar_ordem_palavras_embaralhada.py", "tfidf_naive_bayes/controle_ordem_palavras_embaralhada.txt", "ordem_palavras_embaralhada/"],
        ["6.11", "scripts/artigo/experimento_b2w_idade_real.py", "tfidf_naive_bayes/experimento_b2w_idade_real.txt", "b2w_idade_real/"],
        ["6.12", "scripts/artigo/experimento_dg_idade_real.py", "tfidf_naive_bayes/experimento_dg_idade_real.txt", "dg_idade_real/"],
        ["6.13", "scripts/exploratorio/testar_peso_b2w_menor.py", "tfidf_naive_bayes/teste_peso_b2w_menor.txt", "peso_b2w_menor/"],
        ["6.14", "scripts/exploratorio/experimento_fala_informal.py", "tfidf_naive_bayes/experimento_fala_informal.txt", "fala_informal/"],
        ["6.15", "scripts/exploratorio/testar_sem_essay_br.py", "sem_essay_br/sem_essay_br.*", "sem_essay_br/"],
        ["6.16", "scripts/exploratorio/testar_reducao_essay_br.py", "sem_essay_br/reducao_essay_br*.csv", "sem_essay_br/reducao_essay_br.png"],
        ["6.17", "src/modeling/train_transformer_local.py, notebooks/finetune_transformer_colab.ipynb",
         "transformer_bert-base-portuguese-cased/relatorio_smoke.txt", "transformer_…/"],
        ["n/d", "scripts/exploratorio/gerar_graficos.py, scripts/exploratorio/gerar_relatorio_pdf.py", "n/d", "todos / este PDF"],
    ], [0.65, 2.55, 2.35, 1.6], "Onde está cada coisa no repositório.")
    p("Para reproduzir tudo a partir dos dados já coletados:")
    code("python src/exploration/build_and_explore.py\n"
         "python src/modeling/split_data.py\n"
         "python src/features/evaluate_features.py\n"
         "python src/modeling/train_baseline.py            # e cada script listado acima\n"
         "python scripts/exploratorio/gerar_graficos.py\n"
         "python scripts/exploratorio/gerar_relatorio_pdf.py")


def main():
    d = carregar()
    capa(d)
    sumario()
    secao_introducao(d)
    secao_ferramentas(d)
    secao_dataset(d)
    secao_atributos(d)
    secao_protocolo()
    secao_experimentos(d)
    secao_discussao_essay(d)
    secao_sintese(d)
    secao_limitacoes()
    secao_pendencias()
    secao_referencias()
    apendice()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = Doc(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
              title="TextAge-PT: relatório de experimentos", author="Leonardo Girardi Leal")
    doc.multiBuild(story, onLaterPages=rodape)
    print(f"💾 {OUT}")


if __name__ == "__main__":
    main()
