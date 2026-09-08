"""
scripts/build_tabela_atributos.py

Consolida as métricas atuais do dataset TextAge-PT num único Excel
organizado por abas — pedido do Leo pra manter tudo num lugar só.

Não recalcula nada: os números aqui são os já reportados pelos scripts do
pipeline (build_and_explore.py, split_data.py, evaluate_features.py) nas
últimas execuções documentadas (13/08/2026). Se o pipeline rodar de novo e
os números mudarem, este script precisa ser atualizado manualmente — ele
não lê os CSVs de outputs/results/ automaticamente, é um snapshot.

Uso:
    pip install openpyxl   # só se ainda não estiver instalado no venv
    python scripts/build_tabela_atributos.py

Gera: outputs/results/tabela_metricas_dataset.xlsx
"""

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path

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


def sheet_resumo(wb):
    ws = wb.active
    ws.title = "Resumo do Dataset"
    ws["A1"] = "TextAge-PT — Resumo do dataset (última execução: 13/08/2026)"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Fonte: src/exploration/build_and_explore.py — data/final/textage_pt.csv (237.444 linhas, filtro de idioma desativado)"
    ws["A2"].font = NOTE_FONT

    ws["A4"] = "Visão geral"
    ws["A4"].font = SECTION_FONT
    geral = [
        ("Total de entradas", 237444),
        ("Menor de idade (<18)", "116.929 (49,2%)"),
        ("Maior de idade (≥18)", "120.515 (50,8%)"),
        ("Razão adultos/menores", "1,0x"),
        ("Entradas com idade individual anotada", "168.325 (70,9%)"),
        ("Faixa etária (fontes com idade)", "0–110 anos"),
        ("Idade média (fontes com idade)", "29,9 anos"),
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
    fonte_rows = [
        ("B2W-Reviews", 120515, 0, 120515, "50,8%"),
        ("Essay-BR", 0, 69075, 69075, "29,1%"),
        ("CHILDES-PT", 0, 43542, 43542, "18,3%"),
        ("Redações do 5º ano", 0, 4312, 4312, "1,8%"),
    ]
    r = write_table(ws, r, headers, fonte_rows, [22, 14, 14, 12, 12], numeric_cols=(2, 3, 4))

    r += 1
    ws.cell(row=r, column=1, value="Comprimento das entradas (palavras)").font = SECTION_FONT
    r += 1
    headers = ["Classe", "média", "desvio padrão", "mín", "mediana", "máx"]
    comp_rows = [
        ("Maior (≥18)", 22.9, 21.7, 3.0, 16.0, 628.0),
        ("Menor (<18)", 19.0, 15.3, 3.0, 15.0, 231.0),
    ]
    r = write_table(ws, r, headers, comp_rows, [16, 10, 14, 8, 10, 8], numeric_cols=(2, 3, 4, 5, 6))

    r += 1
    ws.cell(row=r, column=1, value="Vocabulário").font = SECTION_FONT
    r += 1
    headers = ["Classe", "Total de palavras", "Palavras únicas", "Type-token ratio"]
    voc_rows = [
        ("Menor (<18)", 2216285, 90846, 0.041),
        ("Maior (≥18)", 2762071, 103542, 0.037),
    ]
    write_table(ws, r, headers, voc_rows, [16, 18, 16, 16], numeric_cols=(2, 3, 4))


def sheet_limpeza_split(wb):
    ws = wb.create_sheet("Limpeza e Split")
    ws["A1"] = "Relatório de limpeza (seção 6.3) e split treino/val/teste"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Fonte: src/cleaning/clean_text.py + src/modeling/split_data.py — execução de 13/08/2026"
    ws["A2"].font = NOTE_FONT

    ws["A4"] = "Limpeza"
    ws["A4"].font = SECTION_FONT
    limpeza = [
        ("Entradas iniciais (pós-consolidação)", 237710),
        ("Após remoção de ruído", 237710),
        ("Após filtro de comprimento (mín. 3 tokens)", 237708),
        ("Filtro de idioma", "Desativado (ver configs/config.yaml — auditoria de falsos positivos, 10/08/2026)"),
        ("Descartadas por idade inválida", 0),
        ("Duplicatas removidas", 264),
        ("Total final", 237444),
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
    split_rows = [
        ("Treino", 166210, "70,0%", 90070, 81850, "49,2%"),
        ("Validação", 35616, "15,0%", 19214, 17539, "49,2%"),
        ("Teste", 35618, "15,0%", 19337, 17540, "49,2%"),
    ]
    r = write_table(ws, r, headers, split_rows, [14, 12, 10, 14, 12, 12], numeric_cols=(2, 4, 5))

    r += 1
    ws.cell(row=r, column=1, value="Verificação de vazamento entre partições: 0 grupos em mais de um split (OK)").font = LABEL_FONT
    r += 2

    ws.cell(row=r, column=1, value="Distribuição por fonte em cada split (% de linhas da fonte)").font = SECTION_FONT
    r += 1
    headers = ["Fonte", "Teste", "Treino", "Validação"]
    dist_rows = [
        ("B2W-Reviews", "15,0%", "70,0%", "15,0%"),
        ("CHILDES-PT", "14,4%", "68,8%", "16,8%"),
        ("Essay-BR", "15,3%", "70,7%", "14,0%"),
        ("Redações do 5º ano", "16,8%", "71,1%", "12,1%"),
    ]
    write_table(ws, r, headers, dist_rows, [22, 12, 12, 12])


def sheet_atributos(wb):
    ws = wb.create_sheet("Atributos - Avaliação")
    ws["A1"] = "Avaliação dos 39 atributos linguísticos"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Fonte: src/features/evaluate_features.py — 13/08/2026, sobre data/final/textage_pt_prepared.parquet (237.444 linhas). Ver aba Legenda para metodologia."
    ws["A2"].font = NOTE_FONT

    headers = [
        "Atributo", "Categoria", "Fundamentação (literatura)",
        "r Pearson - Idade real (CHILDES-PT, n=43498)", "r Spearman - Idade real (CHILDES-PT)",
        "r Pearson - Idade real (B2W-Reviews, n=120515)", "r Spearman - Idade real (B2W-Reviews)",
        "r Pearson - Classe (menor=1/maior=0, n=237444)", "r Spearman - Classe",
        "Redundante com (|r| >= 0,80)", "Observações",
    ]

    rows = [
        ("uppercase_ratio", "Estilo/superfície", "Peersman 2011; Nguyen 2011/2013 (marcador de idade em CMC)", -0.0909, -0.0076, 0.0463, 0.0307, -0.1397, -0.3726, "is_all_caps", ""),
        ("is_all_caps", "Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", -0.0120, -0.0176, 0.0397, 0.0392, -0.1095, -0.1095, "uppercase_ratio", ""),
        ("exclamation_rate", "Estilo/superfície", "Peersman 2011; Nguyen 2011/2013 (marcador CMC geral)", -0.0467, -0.0394, -0.0051, -0.0898, -0.0432, -0.2982, "", ""),
        ("question_rate", "Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", 0.0431, 0.0646, 0.0044, -0.0038, 0.0101, 0.0593, "", ""),
        ("elongation_count", "Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", 0.0229, 0.0201, 0.0005, -0.0077, -0.0270, -0.0773, "", ""),
        ("laughter_marker", "Estilo/superfície", "Sem citação acadêmica peer-reviewed encontrada; documentado culturalmente (imprensa) como marcador geracional", 0.0124, 0.0073, -0.0212, -0.0213, -0.0443, -0.0443, "", ""),
        ("emoji_count", "Estilo/superfície", "Peersman 2011; Nguyen 2011/2013", None, None, -0.0050, -0.0140, -0.0082, -0.0203, "", "Sem variância suficiente dentro do CHILDES-PT (quase zero ocorrências) para testar correlação"),
        ("n_chars", "Conteúdo/estrutura", "DuBay 2004 (legibilidade)", 0.4039, 0.4075, -0.0490, -0.0493, -0.0977, -0.1282, "n_words", ""),
        ("n_words", "Conteúdo/estrutura", "DuBay 2004", 0.3925, 0.3755, -0.0582, -0.0642, -0.1047, -0.1298, "n_chars", ""),
        ("n_sentences", "Conteúdo/estrutura", "DuBay 2004", None, None, -0.0012, -0.0050, -0.4198, -0.6206, "", "Sem variância suficiente dentro do CHILDES-PT (quase sempre 1 sentença) para testar correlação"),
        ("avg_word_length", "Conteúdo/estrutura", "DuBay 2004", 0.2440, 0.2694, 0.0335, 0.0743, -0.1873, -0.2017, "", ""),
        ("avg_sentence_length", "Conteúdo/estrutura", "DuBay 2004", 0.3925, 0.3755, -0.0586, -0.0646, 0.2574, 0.1816, "", ""),
        ("type_token_ratio", "Conteúdo/estrutura", "Templin 1957 (diversidade lexical)", -0.0990, -0.1233, 0.0267, 0.0342, 0.0199, 0.0267, "hapax_ratio", ""),
        ("hapax_ratio", "Conteúdo/estrutura", "Templin 1957", -0.0889, -0.1187, 0.0277, 0.0332, 0.0176, 0.0324, "type_token_ratio", ""),
        ("first_person_ratio", "Conteúdo/estrutura", "Pennebaker & Stone 2003", 0.1965, 0.2381, 0.0096, -0.0067, -0.0660, -0.2045, "", ""),
        ("second_person_ratio", "Conteúdo/estrutura", "Pennebaker & Stone 2003", 0.0326, 0.0629, 0.0028, -0.0062, 0.0193, -0.0600, "", ""),
        ("third_person_ratio", "Conteúdo/estrutura", "Pennebaker & Stone 2003", 0.1855, 0.2400, -0.0167, -0.0374, 0.1207, 0.0934, "", ""),
        ("article_ratio", "Conteúdo/estrutura", "Schler et al. 2006", -0.0378, 0.0132, 0.0062, 0.0010, 0.1262, 0.0965, "", ""),
        ("preposition_ratio", "Conteúdo/estrutura", "Schler et al. 2006", 0.0978, 0.1827, 0.0229, 0.0178, 0.0357, 0.0387, "", ""),
        ("conjunction_ratio", "Conteúdo/estrutura", "Schler et al. 2006", 0.1926, 0.2816, -0.0037, -0.0106, -0.0440, -0.0849, "", ""),
        ("negation_ratio", "Conteúdo/estrutura", "Categoria LIWC (Tausczik & Pennebaker 2010)", -0.0231, 0.0546, -0.0200, -0.0341, -0.0614, -0.1765, "", ""),
        ("intensifier_ratio", "Conteúdo/estrutura", "Biber 1988 (amplifiers)", 0.0184, 0.0733, -0.0340, -0.0465, -0.3557, -0.4145, "", ""),
        ("diminutive_ratio", "Conteúdo/estrutura", "Sem estudo quantitativo ligando à idade; só embasamento qualitativo de registro (morfologia do PT)", 0.0238, 0.0937, -0.0266, -0.0347, 0.0571, -0.0082, "", ""),
        ("long_word_ratio", "Conteúdo/estrutura", "Gunning 1952 (Fog Index)", 0.1198, 0.1931, 0.0732, 0.0809, -0.2293, -0.1595, "", ""),
        ("comma_rate", "Conteúdo/estrutura", "Biber 1988 (pontuação como marcador de registro)", -0.1345, -0.0716, -0.0315, -0.0559, -0.0424, -0.0449, "", ""),
        ("semicolon_colon_rate", "Conteúdo/estrutura", "Biber 1988", -0.0074, 0.0125, 0.0017, 0.0010, 0.0024, 0.0144, "", ""),
        ("avg_syllables_per_word", "Conteúdo/estrutura", "Componente do Flesch (Martins et al. 1996)", 0.0991, 0.1124, 0.0349, 0.0742, -0.1848, -0.1972, "flesch_reading_ease_pt; flesch_kincaid_grade_pt", ""),
        ("flesch_reading_ease_pt", "Conteúdo/estrutura", "Martins, Ghiraldelo, Nunes & Oliveira Jr. 1996", -0.2028, -0.1839, -0.0248, -0.0534, 0.1051, 0.0602, "avg_syllables_per_word; flesch_kincaid_grade_pt", "Intercepto corrigido de 206,835 para 248,835 em 13/08/2026 (constante do Flesch em inglês, atribuição errada anterior)"),
        ("flesch_kincaid_grade_pt", "Conteúdo/estrutura", "Fórmula original em inglês; sem evidência de que Martins et al. 1996 tenham recalibrado este índice especificamente", 0.3145, 0.2384, 0.0059, 0.0215, 0.0129, 0.0386, "avg_syllables_per_word; flesch_reading_ease_pt", ""),
        ("oov_rate", "Conteúdo/estrutura", "PAN / Rangel et al. 2013", 0.0002, 0.0813, -0.0233, -0.0452, -0.0368, -0.1319, "", "Requer pyspellchecker instalado; fica vazio se ausente"),
        ("sentiment_polarity_mean", "Sentimento", "OpLexicon v3.0, Souza & Vieira 2012", 0.0165, 0.0257, -0.0016, -0.0017, -0.2627, -0.2659, "", "Requer léxico OpLexicon baixado localmente em data/lexicons/; fica vazio se ausente"),
        ("sentiment_coverage_ratio", "Sentimento", "OpLexicon v3.0, Souza & Vieira 2012", 0.0294, 0.1215, -0.0025, 0.0001, -0.0516, -0.0509, "", "Requer léxico OpLexicon baixado localmente; fica vazio se ausente"),
        ("noun_ratio", "POS/tempo verbal (spaCy)", "Biber 1988 (Multidimensional Analysis)", -0.0654, -0.0492, 0.0021, 0.0042, 0.0238, 0.0742, "", "Requer spaCy pt_core_news_sm instalado"),
        ("verb_ratio", "POS/tempo verbal (spaCy)", "Biber 1988", -0.0351, -0.0186, -0.0130, -0.0119, 0.0280, -0.0520, "", "Requer spaCy pt_core_news_sm instalado"),
        ("adj_ratio", "POS/tempo verbal (spaCy)", "Biber 1988", -0.0517, 0.0391, -0.0011, -0.0056, -0.2014, -0.2550, "", "Requer spaCy pt_core_news_sm instalado"),
        ("adv_ratio", "POS/tempo verbal (spaCy)", "Biber 1988", 0.0214, 0.1204, -0.0236, -0.0294, -0.1001, -0.2524, "", "Requer spaCy pt_core_news_sm instalado"),
        ("past_tense_ratio", "POS/tempo verbal (spaCy)", "Pennebaker & Stone 2003", 0.2552, 0.2519, -0.0318, -0.0384, -0.3009, -0.3635, "", "Requer spaCy pt_core_news_sm instalado"),
        ("present_tense_ratio", "POS/tempo verbal (spaCy)", "Pennebaker & Stone 2003", -0.1185, -0.0716, -0.0053, -0.0064, 0.1629, 0.1877, "", "Requer spaCy pt_core_news_sm instalado"),
        ("future_tense_ratio", "POS/tempo verbal (spaCy)", "Pennebaker & Stone 2003 (testa a hipótese diretamente)", -0.0052, 0.0374, 0.0075, -0.0037, 0.0593, -0.0333, "", "Requer spaCy pt_core_news_sm instalado; inclui detecção de futuro perifrástico (ir + infinitivo), além do morfológico"),
    ]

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


def sheet_redundancia(wb):
    ws = wb.create_sheet("Redundância")
    ws["A1"] = "Pares de atributos redundantes (|r| >= 0,80, dataset inteiro)"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Fonte: src/features/evaluate_features.py, matriz de correlação — outputs/results/atributos_redundantes.csv"
    ws["A2"].font = NOTE_FONT

    headers = ["Atributo 1", "Atributo 2", "r Pearson"]
    rows = [
        ("n_chars", "n_words", 0.9853),
        ("type_token_ratio", "hapax_ratio", 0.9810),
        ("avg_syllables_per_word", "flesch_reading_ease_pt", -0.9636),
        ("uppercase_ratio", "is_all_caps", 0.9416),
        ("flesch_reading_ease_pt", "flesch_kincaid_grade_pt", -0.9344),
        ("avg_syllables_per_word", "flesch_kincaid_grade_pt", 0.8051),
    ]
    write_table(ws, 4, headers, rows, [26, 26, 14], numeric_cols=(3,))


def sheet_legenda(wb):
    ws = wb.create_sheet("Legenda")
    ws["A1"] = "TextAge-PT — metodologia e referências"
    ws["A1"].font = TITLE_FONT

    linhas = [
        ("", CELL_FONT),
        ("Testes de correlação com idade real (CHILDES-PT e B2W-Reviews)", LABEL_FONT),
        ("Correlação (Pearson e Spearman) entre cada atributo e a idade real, calculada SEPARADAMENTE dentro de cada fonte que tem idade individualmente variável. CHILDES-PT: 0-9 anos, n=43.498. B2W-Reviews: 18-110 anos, n=120.515. Essay-BR e Redações do 5º ano ficam de fora: idade fixa por fonte inteira (15 e 10 anos), sem variância para correlacionar.", CELL_FONT),
        ("", CELL_FONT),
        ("Teste de correlação com a classe", LABEL_FONT),
        ("Correlação point-biserial (Pearson entre variável contínua e binária) entre cada atributo e a classe underage (menor=1, maior=0), sobre o dataset inteiro (237.444 linhas, todas as fontes).", CELL_FONT),
        ("", CELL_FONT),
        ("Coluna 'Redundante com'", LABEL_FONT),
        ("Pares de atributos com |r| >= 0,80 entre si, calculado sobre o dataset inteiro.", CELL_FONT),
        ("", CELL_FONT),
        ("Referências citadas", LABEL_FONT),
        ("Biber, D. (1988). Variation Across Speech and Writing. Cambridge University Press.", CELL_FONT),
        ("DuBay, W. H. (2004). The Principles of Readability.", CELL_FONT),
        ("Gunning, R. (1952). The Technique of Clear Writing.", CELL_FONT),
        ("Martins, T. B. F.; Ghiraldelo, C. M.; Nunes, M. G. V.; Oliveira Jr., O. N. (1996). Readability Formulas Applied to Textbooks in Brazilian Portuguese. ICMC-USP.", CELL_FONT),
        ("Nguyen, D. et al. (2011/2013). Age prediction from text / Why gender and age prediction from tweets is hard.", CELL_FONT),
        ("Peersman, C.; Daelemans, W.; Van Vaerenbergh, L. (2011). Predicting Age and Gender in Online Social Networks.", CELL_FONT),
        ("Pennebaker, J. W.; Stone, L. D. (2003). Words of Wisdom: Language Use Over the Life Span. JPSP, 85(2), 291-301.", CELL_FONT),
        ("Rangel, F. et al. (2013). Overview of the Author Profiling Task at PAN 2013.", CELL_FONT),
        ("Schler, J.; Koppel, M.; Argamon, S.; Pennebaker, J. W. (2006). Effects of Age and Gender on Blogging. AAAI Spring Symposium.", CELL_FONT),
        ("Souza, M.; Vieira, R. (2012). Sentiment Analysis on Twitter Data for Portuguese Language. PROPOR. (OpLexicon v3.0)", CELL_FONT),
        ("Tausczik, Y. R.; Pennebaker, J. W. (2010). The Psychological Meaning of Words: LIWC and Computerized Text Analysis Methods.", CELL_FONT),
        ("Templin, M. C. (1957). Certain Language Skills in Children.", CELL_FONT),
    ]
    for i, (text, font) in enumerate(linhas, start=2):
        c = ws.cell(row=i, column=1, value=text)
        c.font = font
        c.alignment = WRAP
    ws.column_dimensions["A"].width = 130


def main():
    wb = openpyxl.Workbook()
    sheet_resumo(wb)
    sheet_limpeza_split(wb)
    sheet_atributos(wb)
    sheet_redundancia(wb)
    sheet_legenda(wb)

    out_dir = Path("outputs/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tabela_metricas_dataset.xlsx"
    wb.save(out_path)
    print(f"Salvo em {out_path.resolve()}")


if __name__ == "__main__":
    main()
