"""
scripts/build_tabela_atributos.py

Consolida as métricas atuais do dataset TextAge-PT num único Excel
organizado por abas — pedido do Leo pra manter tudo num lugar só.

Lê os números direto dos artefatos do pipeline (nunca hardcoded), então
basta rodar de novo depois de qualquer reprocessamento — sem precisar
atualizar este script manualmente:
  - data/final/textage_pt.csv                        (visão geral, seção "Resumo")
  - outputs/results/dataset/relatorio_limpeza.json    (seção "Limpeza" — gerado por
    src/exploration/build_and_explore.py)
  - data/final/textage_pt_splits.csv                  (seção "Split")
  - outputs/results/dataset/correlacao_idade_{childes_pt,b2w_reviews}.csv,
    correlacao_classe_underage.csv,
    atributos_redundantes.csv                         (gerados por
    src/features/evaluate_features.py)

Categoria, fundamentação na literatura e observações de cada atributo
NÃO vêm de nenhum artefato — são curadoria manual (ver ATRIBUTOS_META
abaixo) e continuam precisando ser atualizadas à mão quando um atributo
novo entra ou uma observação muda.

Pré-requisito: rodar antes (nessa ordem) src/exploration/build_and_explore.py,
src/modeling/split_data.py e src/features/evaluate_features.py.

Uso:
    pip install openpyxl   # só se ainda não estiver instalado no venv
    python scripts/build_tabela_atributos.py

Gera: outputs/results/dataset/tabela_metricas_dataset.xlsx
"""

import datetime
from pathlib import Path

import json
import openpyxl
import pandas as pd
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

FONT_NAME = "Calibri"
TITLE_FONT = Font(name=FONT_NAME, size=13, bold=True, color="1F3864")
SECTION_FONT = Font(name=FONT_NAME, size=11, bold=True, color="1F3864")
LABEL_FONT = Font(name=FONT_NAME, size=10, bold=True)
CELL_FONT = Font(name=FONT_NAME, size=10)
NOTE_FONT = Font(name=FONT_NAME, size=9, italic=True, color="595959")
HEADER_FONT = Font(name=FONT_NAME, size=10, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
STRIPE_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="top", wrap_text=True)
RIGHT = Alignment(horizontal="right", vertical="top")

RESULTS_DIR = Path("outputs/results/dataset")
DATA_FINAL = Path("data/final")

# Curadoria manual: categoria, fundamentação na literatura e observações de
# cada atributo — não existe em nenhum CSV do pipeline, precisa ser mantida
# à mão. Chave = nome da coluna em src/features/extract_features.py.
ATRIBUTOS_META = {
    "uppercase_ratio": ("Estilo/superfície", "Peersman 2011; Nguyen 2011/2013 (marcador de idade em CMC)", ""),
    "is_all_caps": ("Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", ""),
    "exclamation_rate": ("Estilo/superfície", "Peersman 2011; Nguyen 2011/2013 (marcador CMC geral)", ""),
    "question_rate": ("Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", ""),
    "elongation_count": ("Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", ""),
    "laughter_marker": ("Estilo/superfície", "Sem citação acadêmica peer-reviewed encontrada; documentado culturalmente (imprensa) como marcador geracional", ""),
    "emoji_count": ("Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", "Sem variância suficiente dentro do CHILDES-PT (quase zero ocorrências) para testar correlação"),
    "n_chars": ("Conteúdo/estrutura", "DuBay 2004 (legibilidade)", ""),
    "n_words": ("Conteúdo/estrutura", "DuBay 2004", ""),
    "n_sentences": ("Conteúdo/estrutura", "DuBay 2004", "Sem variância suficiente dentro do CHILDES-PT (quase sempre 1 sentença) para testar correlação"),
    "avg_word_length": ("Conteúdo/estrutura", "DuBay 2004", ""),
    "avg_sentence_length": ("Conteúdo/estrutura", "DuBay 2004", ""),
    "type_token_ratio": ("Conteúdo/estrutura", "Templin 1957 (diversidade lexical)", ""),
    "hapax_ratio": ("Conteúdo/estrutura", "Templin 1957", ""),
    "first_person_ratio": ("Conteúdo/estrutura", "Pennebaker & Stone 2003", ""),
    "second_person_ratio": ("Conteúdo/estrutura", "Pennebaker & Stone 2003", ""),
    "third_person_ratio": ("Conteúdo/estrutura", "Pennebaker & Stone 2003", ""),
    "article_ratio": ("Conteúdo/estrutura", "Schler et al. 2006", ""),
    "preposition_ratio": ("Conteúdo/estrutura", "Schler et al. 2006", ""),
    "conjunction_ratio": ("Conteúdo/estrutura", "Schler et al. 2006", ""),
    "negation_ratio": ("Conteúdo/estrutura", "Categoria LIWC (Tausczik & Pennebaker 2010)", ""),
    "intensifier_ratio": ("Conteúdo/estrutura", "Biber 1988 (amplifiers)", ""),
    "diminutive_ratio": ("Conteúdo/estrutura", "Sem estudo quantitativo ligando à idade; só embasamento qualitativo de registro (morfologia do PT)", ""),
    "long_word_ratio": ("Conteúdo/estrutura", "Gunning 1952 (Fog Index)", ""),
    "comma_rate": ("Conteúdo/estrutura", "Biber 1988 (pontuação como marcador de registro)", ""),
    "semicolon_colon_rate": ("Conteúdo/estrutura", "Biber 1988", ""),
    "avg_syllables_per_word": ("Conteúdo/estrutura", "Componente do Flesch (Martins et al. 1996)", ""),
    "flesch_reading_ease_pt": ("Conteúdo/estrutura", "Martins, Ghiraldelo, Nunes & Oliveira Jr. 1996", "Intercepto corrigido de 206,835 para 248,835 em 13/08/2026 (constante do Flesch em inglês, atribuição errada anterior)"),
    "flesch_kincaid_grade_pt": ("Conteúdo/estrutura", "Fórmula original em inglês; sem evidência de que Martins et al. 1996 tenham recalibrado este índice especificamente", ""),
    "oov_rate": ("Conteúdo/estrutura", "PAN / Rangel et al. 2013", "Requer pyspellchecker instalado; fica vazio se ausente"),
    "sentiment_polarity_mean": ("Sentimento", "OpLexicon v3.0, Souza & Vieira 2012", "Requer léxico OpLexicon baixado localmente em data/lexicons/; fica vazio se ausente"),
    "sentiment_coverage_ratio": ("Sentimento", "OpLexicon v3.0, Souza & Vieira 2012", "Requer léxico OpLexicon baixado localmente; fica vazio se ausente"),
    "noun_ratio": ("POS/tempo verbal (spaCy)", "Biber 1988 (Multidimensional Analysis)", "Requer spaCy pt_core_news_sm instalado"),
    "verb_ratio": ("POS/tempo verbal (spaCy)", "Biber 1988", "Requer spaCy pt_core_news_sm instalado"),
    "adj_ratio": ("POS/tempo verbal (spaCy)", "Biber 1988", "Requer spaCy pt_core_news_sm instalado"),
    "adv_ratio": ("POS/tempo verbal (spaCy)", "Biber 1988", "Requer spaCy pt_core_news_sm instalado"),
    "past_tense_ratio": ("POS/tempo verbal (spaCy)", "Pennebaker & Stone 2003", "Requer spaCy pt_core_news_sm instalado"),
    "present_tense_ratio": ("POS/tempo verbal (spaCy)", "Pennebaker & Stone 2003", "Requer spaCy pt_core_news_sm instalado"),
    "future_tense_ratio": ("POS/tempo verbal (spaCy)", "Pennebaker & Stone 2003 (testa a hipótese diretamente)", "Requer spaCy pt_core_news_sm instalado; inclui detecção de futuro perifrástico (ir + infinitivo), além do morfológico"),
}

REFERENCIAS = [
    "Biber, D. (1988). Variation Across Speech and Writing. Cambridge University Press.",
    "DuBay, W. H. (2004). The Principles of Readability.",
    "Gunning, R. (1952). The Technique of Clear Writing.",
    "Martins, T. B. F.; Ghiraldelo, C. M.; Nunes, M. G. V.; Oliveira Jr., O. N. (1996). Readability Formulas Applied to Textbooks in Brazilian Portuguese. ICMC-USP.",
    "Nguyen, D. et al. (2011/2013). Age prediction from text / Why gender and age prediction from tweets is hard.",
    "Peersman, C.; Daelemans, W.; Van Vaerenbergh, L. (2011). Predicting Age and Gender in Online Social Networks.",
    "Pennebaker, J. W.; Stone, L. D. (2003). Words of Wisdom: Language Use Over the Life Span. JPSP, 85(2), 291-301.",
    "Rangel, F. et al. (2013). Overview of the Author Profiling Task at PAN 2013.",
    "Schler, J.; Koppel, M.; Argamon, S.; Pennebaker, J. W. (2006). Effects of Age and Gender on Blogging. AAAI Spring Symposium.",
    "Souza, M.; Vieira, R. (2012). Sentiment Analysis on Twitter Data for Portuguese Language. PROPOR. (OpLexicon v3.0)",
    "Tausczik, Y. R.; Pennebaker, J. W. (2010). The Psychological Meaning of Words: LIWC and Computerized Text Analysis Methods.",
    "Templin, M. C. (1957). Certain Language Skills in Children.",
]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"'{path}' não encontrado. Rode o pipeline antes (ver docstring deste script)."
        )
    return path


def write_table(ws, start_row, headers, data_rows, col_widths, numeric_cols=()):
    """Escreve uma tabela com cabeçalho estilizado a partir de start_row."""
    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=start_row, column=j, value=h)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        c.alignment = CENTER
        c.border = BORDER
    for i, row in enumerate(data_rows):
        r = start_row + 1 + i
        stripe = i % 2 == 1
        for j, val in enumerate(row, start=1):
            c = ws.cell(row=r, column=j, value=val)
            c.font = CELL_FONT
            c.border = BORDER
            if stripe:
                c.fill = STRIPE_FILL
            if j in numeric_cols:
                c.number_format = "0.0000" if isinstance(val, float) else "#,##0"
                c.alignment = RIGHT
            else:
                c.alignment = WRAP
    for j, w in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    return start_row + 1 + len(data_rows)


# ---------------------------------------------------------------------------
# Carregamento dos dados-fonte
# ---------------------------------------------------------------------------

def carregar_dataset() -> pd.DataFrame:
    return pd.read_csv(_require(DATA_FINAL / "textage_pt.csv"), low_memory=False)


def carregar_relatorio_limpeza() -> dict:
    path = _require(RESULTS_DIR / "relatorio_limpeza.json")
    return json.loads(path.read_text(encoding="utf-8"))


def carregar_splits() -> pd.DataFrame:
    return pd.read_csv(_require(DATA_FINAL / "textage_pt_splits.csv"), low_memory=False)


def carregar_correlacoes() -> dict:
    return {
        "childes_pt": pd.read_csv(_require(RESULTS_DIR / "correlacao_idade_childes_pt.csv")).set_index("atributo"),
        "b2w_reviews": pd.read_csv(_require(RESULTS_DIR / "correlacao_idade_b2w_reviews.csv")).set_index("atributo"),
        "classe": pd.read_csv(_require(RESULTS_DIR / "correlacao_classe_underage.csv")).set_index("atributo"),
    }


def carregar_redundancia() -> pd.DataFrame:
    path = RESULTS_DIR / "atributos_redundantes.csv"
    if not path.exists():
        return pd.DataFrame(columns=["atributo_1", "atributo_2", "pearson_r"])
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Abas
# ---------------------------------------------------------------------------

def sheet_resumo(wb, df: pd.DataFrame):
    ws = wb.active
    ws.title = "Resumo do Dataset"
    hoje = datetime.date.today().strftime("%d/%m/%Y")
    ws["A1"] = f"TextAge-PT — Resumo do dataset (gerado em {hoje})"
    ws["A1"].font = TITLE_FONT
    lang_filter = "desativado" if not _language_filter_ativo() else "ativado"
    ws["A2"] = f"Fonte: src/exploration/build_and_explore.py — data/final/textage_pt.csv ({len(df):,} linhas, filtro de idioma {lang_filter})"
    ws["A2"].font = NOTE_FONT

    ws["A4"] = "Visão geral"
    ws["A4"].font = SECTION_FONT

    total = len(df)
    n_menor = int(df["underage"].sum())
    n_maior = total - n_menor
    com_idade = df["age"].notna().sum()
    idade_num = pd.to_numeric(df.loc[df["age"].notna(), "age"], errors="coerce").dropna()

    geral = [
        ("Total de entradas", total),
        ("Menor de idade (<18)", f"{n_menor:,} ({n_menor/total*100:.1f}%)"),
        ("Maior de idade (≥18)", f"{n_maior:,} ({n_maior/total*100:.1f}%)"),
        ("Razão adultos/menores", f"{n_maior/n_menor:.1f}x" if n_menor else "n/d"),
        ("Entradas com idade individual anotada", f"{com_idade:,} ({com_idade/total*100:.1f}%)"),
        (
            "Faixa etária (fontes com idade)",
            f"{int(idade_num.min())}–{int(idade_num.max())} anos" if not idade_num.empty else "n/d",
        ),
        ("Idade média (fontes com idade)", f"{idade_num.mean():.1f} anos" if not idade_num.empty else "n/d"),
    ]
    r = 5
    for label, val in geral:
        ws.cell(row=r, column=1, value=label).font = LABEL_FONT
        ws.cell(row=r, column=2, value=val).font = CELL_FONT
        r += 1

    r += 1
    ws.cell(row=r, column=1, value="Distribuição por fonte").font = SECTION_FONT
    r += 1
    headers = ["Fonte", "Maior (≥18)", "Menor (<18)", "Total", "% do total"]
    por_fonte = (
        df.groupby(["source", "underage"]).size().unstack(fill_value=0).reindex(columns=[False, True], fill_value=0)
    )
    por_fonte.columns = ["maior", "menor"]
    por_fonte["total"] = por_fonte["maior"] + por_fonte["menor"]
    por_fonte = por_fonte.sort_values("total", ascending=False)
    fonte_rows = [
        (fonte, int(row["maior"]), int(row["menor"]), int(row["total"]), f"{row['total']/total*100:.1f}%")
        for fonte, row in por_fonte.iterrows()
    ]
    r = write_table(ws, r, headers, fonte_rows, [22, 14, 14, 12, 12], numeric_cols=(2, 3, 4))

    r += 1
    ws.cell(row=r, column=1, value="Comprimento das entradas (palavras)").font = SECTION_FONT
    r += 1
    headers = ["Classe", "média", "desvio padrão", "mín", "mediana", "máx"]
    n_words = df["text"].astype(str).str.split().str.len()
    stats = n_words.groupby(df["underage"]).describe()
    comp_rows = []
    for label, is_minor in [("Maior (≥18)", False), ("Menor (<18)", True)]:
        s = stats.loc[is_minor]
        comp_rows.append((label, round(s["mean"], 1), round(s["std"], 1), s["min"], s["50%"], s["max"]))
    r = write_table(ws, r, headers, comp_rows, [16, 10, 14, 8, 10, 8], numeric_cols=(2, 3, 4, 5, 6))

    r += 1
    ws.cell(row=r, column=1, value="Vocabulário").font = SECTION_FONT
    r += 1
    headers = ["Classe", "Total de palavras", "Palavras únicas", "Type-token ratio"]
    voc_rows = []
    for label, is_minor in [("Menor (<18)", True), ("Maior (≥18)", False)]:
        subset = df.loc[df["underage"] == is_minor, "text"].dropna()
        words = " ".join(subset).lower().split()
        unique = len(set(words))
        voc_rows.append((label, len(words), unique, round(unique / len(words), 3) if words else 0))
    write_table(ws, r, headers, voc_rows, [16, 18, 16, 16], numeric_cols=(2, 3, 4))


def _language_filter_ativo() -> bool:
    try:
        import yaml
        with open("configs/config.yaml") as f:
            return bool(yaml.safe_load(f).get("cleaning", {}).get("language_filter", False))
    except Exception:
        return False


def sheet_limpeza_split(wb, clean_report: dict, splits: pd.DataFrame):
    ws = wb.create_sheet("Limpeza e Split")
    hoje = datetime.date.today().strftime("%d/%m/%Y")
    ws["A1"] = "Relatório de limpeza (seção 6.3) e split treino/val/teste"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = f"Fonte: src/cleaning/clean_text.py + src/modeling/split_data.py — gerado em {hoje}"
    ws["A2"].font = NOTE_FONT

    ws["A4"] = "Limpeza"
    ws["A4"].font = SECTION_FONT
    lang_ativo = _language_filter_ativo()
    lang_desc = "Ativado" if lang_ativo else "Desativado (ver configs/config.yaml — auditoria de falsos positivos, 10/08/2026)"
    limpeza = [
        ("Entradas iniciais (pós-consolidação)", clean_report["inicial"]),
        ("Após remoção de ruído", clean_report["apos_limpeza_ruido"]),
        (
            "Após filtro de comprimento (contagem real via spaCy, min/max de configs/config.yaml)",
            clean_report["apos_filtro_comprimento"],
        ),
        ("Filtro de idioma", lang_desc),
        ("Descartadas por idade inválida", clean_report["descartado_idade_invalida"]),
        ("Duplicatas removidas", clean_report["duplicatas_removidas"]),
        ("Total final", clean_report["final"]),
    ]
    r = 5
    for label, val in limpeza:
        ws.cell(row=r, column=1, value=label).font = LABEL_FONT
        ws.cell(row=r, column=2, value=val).font = CELL_FONT
        r += 1

    r += 1
    ws.cell(row=r, column=1, value="Split treino/validação/teste (agrupado por group_id + estratificado por classe)").font = SECTION_FONT
    r += 1
    headers = ["Partição", "Linhas", "% do total", "Grupos únicos", "Menores", "% menores"]
    total_splits = len(splits)
    split_rows = []
    nomes = {"train": "Treino", "val": "Validação", "test": "Teste"}
    for split_key, label in nomes.items():
        subset = splits[splits["split"] == split_key]
        n = len(subset)
        n_menor = int(subset["underage"].sum())
        n_grupos = subset["group_id"].nunique()
        split_rows.append(
            (label, n, f"{n/total_splits*100:.1f}%", n_grupos, n_menor, f"{n_menor/n*100:.1f}%" if n else "n/d")
        )
    r = write_table(ws, r, headers, split_rows, [14, 12, 10, 14, 12, 12], numeric_cols=(2, 4, 5))

    r += 1
    vazamento = (splits.groupby("group_id")["split"].nunique() > 1).sum()
    status = "OK" if vazamento == 0 else "ALERTA"
    ws.cell(row=r, column=1, value=f"Verificação de vazamento entre partições: {vazamento} grupos em mais de um split ({status})").font = LABEL_FONT
    r += 2

    ws.cell(row=r, column=1, value="Distribuição por fonte em cada split (% de linhas da fonte)").font = SECTION_FONT
    r += 1
    headers = ["Fonte", "Teste", "Treino", "Validação"]
    dist = splits.groupby(["source", "split"]).size().unstack(fill_value=0)
    dist_pct = dist.div(dist.sum(axis=1), axis=0).mul(100)
    dist_rows = [
        (fonte, f"{row.get('test', 0):.1f}%", f"{row.get('train', 0):.1f}%", f"{row.get('val', 0):.1f}%")
        for fonte, row in dist_pct.iterrows()
    ]
    write_table(ws, r, headers, dist_rows, [22, 12, 12, 12])


def sheet_atributos(wb, correlacoes: dict, redundancia: pd.DataFrame):
    ws = wb.create_sheet("Atributos - Avaliação")
    hoje = datetime.date.today().strftime("%d/%m/%Y")
    n_childes = int(correlacoes["childes_pt"]["n"].max()) if not correlacoes["childes_pt"].empty else 0
    n_b2w = int(correlacoes["b2w_reviews"]["n"].max()) if not correlacoes["b2w_reviews"].empty else 0
    n_classe = int(correlacoes["classe"]["n"].max()) if not correlacoes["classe"].empty else 0

    ws["A1"] = f"Avaliação dos {len(ATRIBUTOS_META)} atributos linguísticos"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = (
        f"Fonte: src/features/evaluate_features.py — gerado em {hoje}, sobre "
        f"data/final/textage_pt_prepared.parquet (n={n_classe}). Ver aba Legenda para metodologia."
    )
    ws["A2"].font = NOTE_FONT

    headers = [
        "Atributo", "Categoria", "Fundamentação (literatura)",
        f"r Pearson - Idade real (CHILDES-PT, n={n_childes})", "r Spearman - Idade real (CHILDES-PT)",
        f"r Pearson - Idade real (B2W-Reviews, n={n_b2w})", "r Spearman - Idade real (B2W-Reviews)",
        f"r Pearson - Classe (menor=1/maior=0, n={n_classe})", "r Spearman - Classe",
        "Redundante com (|r| >= 0,80)", "Observações",
    ]

    # "Redundante com": pra cada atributo, junta os parceiros dos pares
    # detectados em matriz_redundancia() (evaluate_features.py) — nas duas
    # direções (a aparece como atributo_1 ou atributo_2).
    redundante_com = {}
    for _, row in redundancia.iterrows():
        redundante_com.setdefault(row["atributo_1"], []).append(row["atributo_2"])
        redundante_com.setdefault(row["atributo_2"], []).append(row["atributo_1"])

    def _r(df_corr: pd.DataFrame, atributo: str, col: str):
        if atributo not in df_corr.index:
            return None
        return round(float(df_corr.loc[atributo, col]), 4)

    rows = []
    for atributo, (categoria, fundamentacao, observacao) in ATRIBUTOS_META.items():
        rows.append((
            atributo, categoria, fundamentacao,
            _r(correlacoes["childes_pt"], atributo, "pearson_r"),
            _r(correlacoes["childes_pt"], atributo, "spearman_r"),
            _r(correlacoes["b2w_reviews"], atributo, "pearson_r"),
            _r(correlacoes["b2w_reviews"], atributo, "spearman_r"),
            _r(correlacoes["classe"], atributo, "pearson_r"),
            _r(correlacoes["classe"], atributo, "spearman_r"),
            "; ".join(redundante_com.get(atributo, [])),
            observacao,
        ))

    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=4, column=j, value=h)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        c.alignment = CENTER
        c.border = BORDER
    for i, row in enumerate(rows):
        r = 5 + i
        for j, val in enumerate(row, start=1):
            c = ws.cell(row=r, column=j, value=val)
            c.font = CELL_FONT
            c.border = BORDER
            if j in (4, 5, 6, 7, 8, 9):
                c.number_format = "0.0000"
                c.alignment = RIGHT
            else:
                c.alignment = WRAP
    widths = [24, 20, 42, 15, 13, 16, 13, 16, 13, 26, 46]
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(headers))}{4 + len(rows)}"


def sheet_redundancia(wb, redundancia: pd.DataFrame):
    ws = wb.create_sheet("Redundância")
    ws["A1"] = "Pares de atributos redundantes (|r| >= 0,80, dataset inteiro)"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Fonte: src/features/evaluate_features.py, matriz de correlação — outputs/results/dataset/atributos_redundantes.csv"
    ws["A2"].font = NOTE_FONT

    headers = ["Atributo 1", "Atributo 2", "r Pearson"]
    rows = [
        (row["atributo_1"], row["atributo_2"], round(float(row["pearson_r"]), 4))
        for _, row in redundancia.sort_values("pearson_r", key=lambda s: s.abs(), ascending=False).iterrows()
    ]
    write_table(ws, 4, headers, rows, [26, 26, 14], numeric_cols=(3,))


def sheet_legenda(wb):
    ws = wb.create_sheet("Legenda")
    ws["A1"] = "TextAge-PT — metodologia e referências"
    ws["A1"].font = TITLE_FONT

    linhas = [
        ("", CELL_FONT),
        ("Testes de correlação com idade real (CHILDES-PT e B2W-Reviews)", LABEL_FONT),
        ("Correlação (Pearson e Spearman) entre cada atributo e a idade real, calculada SEPARADAMENTE dentro de cada fonte que tem idade individualmente variável. Essay-BR e Redações do 5º ano ficam de fora: idade fixa por fonte inteira (15 e 10 anos), sem variância para correlacionar.", CELL_FONT),
        ("", CELL_FONT),
        ("Teste de correlação com a classe", LABEL_FONT),
        ("Correlação point-biserial (Pearson entre variável contínua e binária) entre cada atributo e a classe underage (menor=1, maior=0), sobre o dataset inteiro (todas as fontes).", CELL_FONT),
        ("", CELL_FONT),
        ("Coluna 'Redundante com'", LABEL_FONT),
        ("Pares de atributos com |r| >= 0,80 entre si, calculado sobre o dataset inteiro.", CELL_FONT),
        ("", CELL_FONT),
        ("Referências citadas", LABEL_FONT),
    ] + [(ref, CELL_FONT) for ref in REFERENCIAS]

    for i, (text, font) in enumerate(linhas, start=2):
        c = ws.cell(row=i, column=1, value=text)
        c.font = font
        c.alignment = WRAP
    ws.column_dimensions["A"].width = 130


def main():
    df = carregar_dataset()
    clean_report = carregar_relatorio_limpeza()
    splits = carregar_splits()
    correlacoes = carregar_correlacoes()
    redundancia = carregar_redundancia()

    wb = openpyxl.Workbook()
    sheet_resumo(wb, df)
    sheet_limpeza_split(wb, clean_report, splits)
    sheet_atributos(wb, correlacoes, redundancia)
    sheet_redundancia(wb, redundancia)
    sheet_legenda(wb)

    out_dir = RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tabela_metricas_dataset.xlsx"
    wb.save(out_path)
    print(f"Salvo em {out_path.resolve()}")


if __name__ == "__main__":
    main()
