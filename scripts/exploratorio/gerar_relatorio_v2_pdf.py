"""
scripts/exploratorio/gerar_relatorio_v2_pdf.py

Relatório em PDF dos resultados do dataset v0.2.0 (para o orientador):
teste das fontes candidatas, composição e split da v2, comparação v1 x v2,
teste dos tetos por fonte e os experimentos do relatório principal rodados
de novo na v2. Complementa outputs/relatorio/relatorio_textage_pt.pdf, que
descreve a v1.

Reaproveita o estilo e os blocos de scripts/exploratorio/gerar_relatorio_pdf.py. Os
números NÃO são digitados à mão: são lidos de outputs/results/ e de
data/final/. Se um teste for rodado de novo, basta gerar de novo.

Pré-requisitos: os testes e scripts/exploratorio/gerar_graficos.py.

Uso:
    python scripts/exploratorio/gerar_relatorio_v2_pdf.py

Gera: outputs/relatorio/relatorio_dataset_v2.pdf
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, Spacer
from reportlab.platypus.tableofcontents import TableOfContents

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import gerar_relatorio_pdf as rp  # noqa: E402
from gerar_relatorio_pdf import CINZA, S, bullets, caixa, f2, fig, h1, h2, milhar, p, pct, story, tabela  # noqa: E402
from src.fontes import FONTES_V1, MODALIDADE, TODAS_FONTES  # noqa: E402

RES, PLOTS = Path("outputs/results"), Path("outputs/plots")
OUT = Path("outputs/relatorio/relatorio_dataset_v2.pdf")
CURTO = rp.CURTO

REFERENCIA_IDADE = {
    "CHILDES-PT": "idade por sessão (cabeçalho CHAT)",
    "Essay-BR": "presumida (redações do ensino médio)",
    "Redações do 5º ano": "série escolar (5º ano)",
    "Olimpíada": "série pela categoria do concurso (5º EF a 1º EM)",
    "B2W-Reviews": "idade por avaliador",
    "C-ORAL-BRASIL": "faixa etária por falante",
    "SP2010": "faixa etária por falante",
    "Discurso & Gramática": "idade exata por informante",
    "PEUL-1980": "idade exata por falante",
}
NOVAS = {"Olimpíada", "SP2010", "PEUL-1980"}


def rodape(canv, doc):
    canv.saveState()
    canv.setFont("DJ", 7.5)
    canv.setFillColor(CINZA)
    canv.drawString(2.2 * cm, 1.2 * cm, "TextAge-PT: resultados do dataset v2")
    canv.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"página {doc.page}")
    canv.restoreState()


def carregar():
    d = {}
    d["prep"] = pd.read_parquet("data/final/textage_pt_prepared.parquet", columns=["source", "underage"])
    d["splits"] = pd.read_csv("data/final/textage_pt_splits.csv", usecols=["source", "underage", "split", "group_id"],
                              low_memory=False)
    d["v1"] = pd.read_csv(RES / "dataset_oficial/v1_6fontes.csv", index_col=0)
    d["v2"] = pd.read_csv(RES / "dataset_oficial/v2.csv", index_col=0)
    d["cada"] = pd.concat([pd.read_csv(RES / f"cada_fonte_nova/{n}.csv") for n in ("cada_fonte_nova", "conjunto_sugerido")
                           if (RES / f"cada_fonte_nova/{n}.csv").exists()]).drop_duplicates(["variante", "algoritmo"])
    d["olimp"] = pd.read_csv(RES / "olimpiada/olimpiada_sem_essay_br.csv")
    d["tetos"] = pd.read_csv(RES / "tetos/tetos.csv")
    d["alg"] = pd.read_csv(RES / "tfidf_algoritmos/comparacao_algoritmos.csv", index_col=0)
    d["alg_v1"] = pd.read_csv("outputs/results_v1_6fontes/tfidf_algoritmos/comparacao_algoritmos.csv", index_col=0)
    d["sem_essay"] = pd.read_csv(RES / "sem_essay_br/sem_essay_br.csv")
    d["sem_essay_v1"] = pd.read_csv("outputs/results_v1_6fontes/sem_essay_br/sem_essay_br.csv")
    d["stop"] = pd.read_csv(RES / "tfidf_stopwords/stopwords.csv")
    d["rem_svm"] = pd.read_csv(RES / "tfidf_algoritmos/remover_termos_de_fonte_svm.csv")
    d["mf"] = pd.read_csv(RES / "tfidf_naive_bayes/varredura_max_features.csv")
    return d


def svm(df, variante):
    return df[(df["variante"] == variante) & (df["algoritmo"] == "SVM linear")].iloc[0]


# ============================== conteúdo ==============================

def capa():
    story.append(Spacer(1, 5 * cm))
    story.append(Paragraph("TextAge-PT", S["capa_t"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Resultados do dataset v2: fontes novas, balanceamento e experimentos", S["capa_s"]))
    story.append(Spacer(1, 1.2 * cm))
    story.append(Paragraph("<b>Complemento ao relatório completo</b> (que descreve a v1, com 6 fontes)", S["capa_s"]))
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("Leonardo Girardi Leal<br/>Orientador: Prof. Aldo Marcelo Paim", S["capa_s"]))
    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph(f"Versão de {date.today().strftime('%d/%m/%Y')}", S["capa_s"]))
    story.append(PageBreak())
    story.append(Paragraph("Sumário", ParagraphStyle("titulo_sumario", parent=S["h1"])))
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc0", fontName="DJ-B", fontSize=9.5, leading=14),
                       ParagraphStyle("toc1", fontName="DJ", fontSize=8.8, leading=12, leftIndent=14)]
    story.append(toc)
    story.append(PageBreak())


def secao_resumo(d):
    v1, v2 = d["v1"], d["v2"]
    h1("1. Resumo")
    p("A v1 do dataset tinha 6 fontes, e cada combinação de classe e modalidade dependia de uma ou duas fontes. O "
      "leave-one-source-out (LOSO: treinar sem uma fonte e medir o acerto nela) mostrava que o modelo reconhecia "
      "sobretudo a fonte, não a idade. A v2 acrescenta três fontes, escolhidas por teste, e aplica tetos por fonte "
      "e classe.")
    bullets([
        f"<b>Generalização:</b> o LOSO médio nas 6 fontes da v1 sobe de {f2(v1['loso_media_originais'].min())}–"
        f"{f2(v1['loso_media_originais'].max())} para {f2(v2['loso_media_originais'].min())}–"
        f"{f2(v2['loso_media_originais'].max())} (4 algoritmos sobre TF-IDF).",
        f"<b>F1 no teste:</b> cai de {f2(v1['f1_test'].min())}–{f2(v1['f1_test'].max())} para "
        f"{f2(v2['f1_test'].min())}–{f2(v2['f1_test'].max())}. O teste ficou mais difícil: agora inclui fontes "
        f"em que a fonte não entrega a classe.",
        f"<b>Idade dentro do mesmo gênero:</b> no PEUL-1980 e no Discurso &amp; Gramática, menores e maiores foram "
        f"registrados no mesmo gênero. Nessas fontes o acerto no teste fica em "
        f"{f2(v2['teste_PEUL-1980'].min())}–{f2(v2['teste_PEUL-1980'].max())} e "
        f"{f2(v2['teste_Discurso & Gramática'].min())}–{f2(v2['teste_Discurso & Gramática'].max())}, "
        f"perto do acaso.",
        "<b>Essay-BR:</b> na v1, tirá-lo era a intervenção que mais melhorava a generalização; na v2, tirá-lo não muda "
        "mais o resultado (Seção 5.2).",
        "<b>Tetos:</b> quatro alternativas foram testadas contra a configuração da v2 e nenhuma foi claramente melhor "
        "(Seção 4).",
    ])


def secao_fontes(d):
    c = d["cada"]
    h1("2. Escolha das fontes novas")
    p("Cinco fontes candidatas foram testadas antes de entrar no dataset. Cada uma foi adicionada <b>sozinha</b> ao "
      "treino da v1, em memória, sem alterar o dataset. O efeito foi medido no LOSO de cada fonte original. Protocolo: "
      "TF-IDF (50 mil features, n-gramas 1–2) com Naive Bayes, Regressão Logística, SVM linear e Random Forest; até "
      "5.000 adultos por fonte nova no treino; classes 50/50 cortando adultos do B2W ou textos do Essay-BR.")
    tabela([["Fonte candidata", "Modalidade", "Quem", "Referência de idade"],
            ["Olimpíada de Língua Portuguesa", "escrita", "menores, 5º EF a 1º EM (Poema, Memórias, Crônica)",
             "série pela categoria do concurso"],
            ["PEUL / Censo 1980", "fala", "14 crianças (7–14), 3 adolescentes, 28 adultos", "idade exata por falante"],
            ["SP2010 (CORAA)", "fala", "adultos", "faixa etária por falante"],
            ["NURC-Recife (CORAA)", "fala", "adultos", "faixa etária por falante"],
            ["MuPe (NILC)", "fala", "287 adultos, 2 adolescentes", "idade exata"]],
           [1.6, 0.8, 2.2, 1.6], "Fontes candidatas testadas.")
    media = c.groupby("variante")["loso_media_originais"].mean()
    ref = media["atual"]
    linhas = [["Variante", "LOSO médio (4 alg.)", "Diferença para a v1"]]
    for v in ["+Olimpíada", "+PEUL-1980", "+SP2010", "+NURC-Recife", "+MuPe", "+Olimpíada+PEUL",
              "+Olimpíada+PEUL+SP2010", "+todas"]:
        if v in media:
            linhas.append([v.replace("+", "+ ").strip(), f2(media[v], 3), f"{media[v] - ref:+.3f}".replace(".", ",")])
    tabela(linhas, [2.4, 1.2, 1.2], "LOSO médio nas 6 fontes da v1 por fonte adicionada (média dos 4 algoritmos). "
                                    f"v1: {f2(ref, 3)}.")
    fig(PLOTS / "fontes_novas/01_ganho_perda_por_fonte.png",
        "Ganho (azul) e perda (vermelho) no LOSO de cada fonte original quando cada fonte candidata é adicionada.")
    p("<b>Leitura.</b> A Olimpíada dá o maior ganho, concentrado nas fontes de menores. O PEUL-1980 é a única "
      "candidata que melhora todas as 6 fontes originais, e é a primeira que ajuda o CHILDES-PT. As três fontes de "
      "fala adulta (SP2010, NURC-Recife, MuPe) têm efeito parecido entre si: ajudam o C-ORAL e o B2W e pioram as "
      "fontes de menores. Por isso só a de melhor saldo, SP2010, entrou. Olimpíada + PEUL-1980 + SP2010 foi a "
      "combinação escolhida.")
    fig(PLOTS / "fontes_novas/02_f1_vs_loso_svm.png",
        "SVM linear: F1 na validação e LOSO médio por variante. O ganho em generalização vem com queda de F1.")
    o = d["olimp"]
    a, b = svm(o, "+Olimpiada"), svm(o, "+Olimpiada-EssayBR")
    h2("2.1 A Olimpíada substitui o Essay-BR?")
    p(f"O rótulo do Essay-BR é presumido, e a Olimpíada tem série verificada. Tirar o Essay-BR sobe a média do LOSO "
      f"(SVM {f2(a['loso_media_originais'])} → {f2(b['loso_media_originais'])}), mas o acerto na própria Olimpíada "
      f"cai de {f2(a['loso_Olimpíada'])} para {f2(b['loso_Olimpíada'])}: sem o Essay-BR, ela vira a única escrita "
      f"de adolescentes. As duas fontes se sustentam; o Essay-BR ficou, com teto de 10 mil textos.")
    fig(PLOTS / "olimpiada_sem_essay_br/loso_olimpiada_essay.png",
        "SVM linear: LOSO médio, da Olimpíada e do Essay-BR com e sem o Essay-BR no treino.")


def secao_dataset(d):
    prep, sp = d["prep"], d["splits"]
    h1("3. O dataset v2")
    p("Mudanças no pipeline: (1) o build carrega só as fontes listadas no <font name='DJM'>configs/config.yaml</font> "
      "(antes lia todo arquivo de <font name='DJM'>data/processed/</font>); (2) tetos por fonte e classe, aplicados "
      "depois da limpeza; (3) split 70/15/15 agrupado por falante/texto e estratificado por fonte × classe. A v1 foi "
      "guardada para comparação.")
    n = prep.groupby(["source", "underage"]).size().unstack(fill_value=0)
    linhas = [["Fonte", "Maior", "Menor", "Modalidade", "Referência de idade"]]
    for f in TODAS_FONTES:
        nome = f + (" (nova)" if f in NOVAS else "")
        linhas.append([nome, milhar(n.loc[f].get(False, 0)), milhar(n.loc[f].get(True, 0)), MODALIDADE[f],
                       REFERENCIA_IDADE[f]])
    linhas.append(["<b>Total</b>", f"<b>{milhar(n[False].sum())}</b>", f"<b>{milhar(n[True].sum())}</b>", "", ""])
    tabela(linhas, [1.9, 0.75, 0.75, 1.0, 2.2],
           f"Composição da v2: {milhar(len(prep))} textos, {pct(prep['underage'].mean())} de menores.")
    caixa("Tetos por fonte × classe", "Essay-BR 10 mil (menor); B2W 30 mil, C-ORAL-BRASIL 13 mil, PEUL-1980 9 mil e "
          "SP2010 9 mil (maior). O critério foi deixar fala e escrita perto de 50/50 dentro de cada classe; na Seção 4 "
          "ele é comparado com alternativas.")
    part = sp.groupby("split").agg(n=("source", "size"), menor=("underage", "mean"), grupos=("group_id", "nunique"))
    linhas = [["Partição", "Textos", "Grupos", "Menores"]]
    for s_, nome in [("train", "treino"), ("val", "validação"), ("test", "teste")]:
        linhas.append([nome, milhar(part.loc[s_, "n"]), milhar(part.loc[s_, "grupos"]), pct(part.loc[s_, "menor"])])
    tabela(linhas, [1, 1, 1, 1], "Split da v2. Nenhum grupo (falante, texto, sessão) aparece em mais de uma partição.")
    peul = sp[(sp["source"] == "PEUL-1980") & (sp["split"] == "test")].groupby("underage")["group_id"].nunique()
    dg = sp[(sp["source"] == "Discurso & Gramática") & (sp["split"] == "test")].groupby("underage")["group_id"].nunique()
    h2("3.1 v1 × v2")
    fig(PLOTS / "dataset_oficial/01_v1_vs_v2.png",
        "F1 no teste e LOSO médio nas 6 fontes da v1, por algoritmo. Mesmo protocolo nas duas versões, com o split "
        "salvo de cada uma.")
    fig(PLOTS / "dataset_oficial/02_acerto_teste_por_fonte_v2.png",
        "v2: acerto por fonte no teste, com todas as fontes no treino.")
    p(f"<b>Leitura.</b> As fontes em que a fonte entrega a classe ficam acima de 0,9. PEUL-1980 e Discurso &amp; "
      f"Gramática, com menores e maiores no mesmo gênero, ficam perto do acaso: é a medida mais direta de idade sem o "
      f"atalho da fonte. <b>Ressalva:</b> o teste tem só {peul.get(True, 0)} menores e {peul.get(False, 0)} maiores no "
      f"PEUL-1980 ({dg.get(True, 0)} e {dg.get(False, 0)} no Discurso &amp; Gramática), então esses números variam "
      f"com a divisão; para o artigo, pedem validação cruzada por falante.")
    fig(PLOTS / "dataset_oficial/03_loso_por_fonte_v2.png", "v2: acerto em cada fonte quando ela sai do treino.")


def secao_tetos(d):
    t = d["tetos"]
    m = t.groupby("config")[["acerto_medio_fontes_teste", "loso_media_9", "teste_Discurso & Gramática",
                             "teste_PEUL-1980", "f1_teste"]].mean()
    nomes = {"A_v2_atual": "A. v2 atual", "B_maior_nivelado": "B. maior nivelado",
             "C_nivelado_essay20": "C. nivelado + Essay-BR 20 mil", "D_nivelado_essay5": "D. nivelado + Essay-BR 5 mil",
             "E_sem_tetos": "E. sem tetos"}
    h1("4. Teste dos tetos")
    p("Antes de rodar os transformers, o critério dos tetos foi comparado com alternativas. O split foi feito uma vez "
      "sobre os dados sem tetos, e os tetos foram aplicados dentro de cada partição; assim, validação e teste têm os "
      "mesmos grupos em todas as configurações. Avaliação: TF-IDF com Naive Bayes, Regressão Logística e SVM linear. A "
      "métrica principal é a média do acerto por fonte, porque o F1 geral muda com a composição do teste.")
    linhas = [["Configuração", "Acerto médio por fonte", "LOSO médio (9)", "D&amp;G teste", "PEUL teste", "F1 teste"]]
    for c_, r in m.iterrows():
        linhas.append([nomes[c_]] + [f2(r[k], 3) for k in m.columns])
    tabela(linhas, [2.2, 1.1, 1, 0.9, 0.9, 0.9], "Configurações de tetos (média dos 3 algoritmos).")
    fig(PLOTS / "tetos/comparacao_configuracoes.png", "Métricas por configuração de tetos.")
    fig(PLOTS / "tetos/loso_por_fonte_vs_v2.png", "SVM linear: LOSO de cada fonte em relação à v2 atual.")
    p("<b>Leitura.</b> As médias ficam dentro de 1 a 2 pontos, o que não é conclusivo com um único split. Nivelar a "
      "classe maior (B a D) melhora C-ORAL, SP2010 e B2W e piora CHILDES e Olimpíada: troca o erro de lado. Sem tetos "
      "(E), a média do LOSO e o D&amp;G pioram e as classes ficam desbalanceadas. A configuração da v2 (A) tem o "
      "melhor D&amp;G, o melhor CHILDES e o maior F1 entre as balanceadas, e é a recomendada.")


def secao_experimentos(d):
    h1("5. Experimentos do relatório principal na v2")
    p("Os experimentos das seções 6.1 a 6.16 do relatório principal foram rodados de novo sobre a v2, com as 9 fontes. "
      "Abaixo, os que mudam a leitura ou a confirmam. Os resultados da v1 estão guardados para comparação.")
    a1, a2 = d["alg_v1"], d["alg"]
    h2("5.1 Algoritmos sobre TF-IDF")
    tabela([["Algoritmo", "F1 val v1", "F1 val v2", "LOSO médio v1", "LOSO médio v2"]] +
           [[a, f2(a1.loc[a, "f1_val"]), f2(a2.loc[a, "f1_val"]), f2(a1.loc[a, "loso_media"]), f2(a2.loc[a, "loso_media"])]
            for a in a2.index], [1.6, 1, 1, 1, 1],
           "F1 na validação e LOSO médio (v1: 6 fontes; v2: 9 fontes).")
    fig(PLOTS / "comparacao_algoritmos_tfidf/f1_vs_loso.png", "v2: F1 e LOSO médio por algoritmo.")
    fig(PLOTS / "loso_tfidf_nb/heatmap_acerto_por_fonte.png",
        "v2, TF-IDF + Naive Bayes: acerto em cada fonte (colunas) quando a fonte da linha sai do treino. "
        "A diagonal é o LOSO.")
    fig(PLOTS / "loso_atributos_rf/heatmap_acerto_por_fonte.png",
        "v2, atributos linguísticos + Random Forest: mesmo teste com os 39 atributos no lugar do vocabulário.")
    s1, s2 = d["sem_essay_v1"], d["sem_essay"]

    def se(df, v):
        return svm(df, v)["loso_media"]

    h2("5.2 O Essay-BR deixou de atrapalhar")
    p(f"Na v1, tirar o Essay-BR (cortando adultos do B2W para manter 50/50) subia o LOSO das outras fontes de "
      f"{f2(se(s1, 'com_essay'))} para {f2(se(s1, 'sem_essay_corte_b2w'))} (SVM). Na v2, vai de "
      f"{f2(se(s2, 'com_essay'))} para {f2(se(s2, 'sem_essay_corte_b2w'))}, praticamente igual, e a curva de redução "
      f"gradual fica plana. Com o teto de 10 mil e a Olimpíada como segunda fonte de escrita de adolescentes, o "
      f"problema desapareceu.")
    fig(PLOTS / "sem_essay_br/reducao_essay_br.png",
        "v2: LOSO médio e por fonte conforme a quantidade de Essay-BR no treino.")
    st = d["stop"]
    so = st[st["algoritmo"] == "SVM linear"].set_index("variante")
    h2("5.3 Fonte e idade continuam inseparáveis no vocabulário")
    rem = d["rem_svm"]
    g = rem[rem["variante"] == "geral"].set_index("pct_removido")
    mf = d["mf"][pd.to_numeric(d["mf"]["max_features"], errors="coerce").notna()]  # tira a linha "sem teto"
    loso_col = "loso_media"
    p(f"Três testes da v1 foram repetidos e mantêm o padrão. <b>Stopwords:</b> tirá-las não melhora o LOSO (SVM "
      f"{f2(so.loc['original', 'loso_media'])} → {f2(so.loc['sem_stopwords', 'loso_media'])}), e só com elas o F1 "
      f"ainda é {f2(so.loc['so_stopwords', 'f1_val'])}. <b>Remover os termos mais associados à fonte</b> nunca "
      f"melhora o LOSO: de {f2(g.loc[0, 'loso_media'])} (0%) a {f2(g.loc[90, 'loso_media'])} (90% removidos). "
      f"<b>Tamanho do vocabulário:</b> o LOSO do Naive Bayes cai de {f2(mf[loso_col].iloc[0])} "
      f"({milhar(mf['max_features'].iloc[0])} features) para {f2(mf[loso_col].iloc[-1])} "
      f"({milhar(mf['max_features'].iloc[-1])}).")
    fig(PLOTS / "remover_termos_de_fonte/comparacao_algoritmos.png",
        "v2: F1 de idade, detectabilidade da fonte e LOSO conforme os termos mais associados à fonte são removidos.")
    fig(PLOTS / "stopwords/f1_e_loso.png", "v2: F1 e LOSO com e sem stopwords.")
    fig(PLOTS / "varredura_max_features/desempenho_e_cobertura.png",
        "v2: desempenho e cobertura conforme o tamanho do vocabulário do TF-IDF.")


def secao_proximos():
    h1("6. Limitações e próximos passos")
    bullets([
        "<b>Idade dentro do mesmo gênero com poucos falantes:</b> o teste do PEUL-1980 e do Discurso &amp; Gramática "
        "tem poucos falantes; validação cruzada por falante antes de usar esses números no artigo.",
        "<b>Qualidade dos rótulos varia:</b> idade exata (PEUL-1980, D&amp;G, B2W, CHILDES-PT), série (Olimpíada, "
        "Redações), faixa etária (C-ORAL, SP2010) e presumida (Essay-BR, 10 mil textos).",
        "<b>Época e região:</b> PEUL-1980 é Rio de Janeiro, 1980–82; SP2010 é São Paulo, 2012–13. Dentro de cada fonte "
        "menores e maiores são da mesma época, mas entre fontes o modelo pode aprender época ou região.",
        "<b>Escrita adulta:</b> o B2W é a única fonte de escrita adulta; o efeito disso será testado à parte "
        "(fala × escrita).",
        "<b>Transformer:</b> só o BERTimbau é avaliado, treinado uma vez na v2, com acerto por fonte no teste. A "
        "pergunta principal é se passa do acaso no PEUL-1980 e no D&amp;G.",
    ])


def main():
    d = carregar()
    capa()
    secao_resumo(d)
    secao_fontes(d)
    secao_dataset(d)
    secao_tetos(d)
    secao_experimentos(d)
    secao_proximos()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = rp.Doc(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm,
                 bottomMargin=2 * cm, title="TextAge-PT: resultados do dataset v2", author="Leonardo Girardi Leal")
    doc.multiBuild(story, onLaterPages=rodape)
    print(f"💾 {OUT}")


if __name__ == "__main__":
    main()
