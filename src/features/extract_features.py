"""
src/features/extract_features.py

Extração de atributos linguísticos/estilométricos, complementares ao texto
bruto. Servem a dois propósitos, pedidos pelo orientador: (1) alimentar o
baseline clássico (Naive Bayes + TF-IDF + estes atributos) e (2) evidenciar
diferenças linguísticas entre menores e maiores de idade na análise
exploratória (seção de resultados do artigo).

Fundamentação: a literatura de author profiling já citada no artigo mostra
que essas dimensões diferenciam autores por idade — vocabulário e estilo
(schler:2006), uso de pronomes e orientação da linguagem (pennebaker:2003),
e traços demográficos extraídos de características de superfície e léxicas
(rangel:2013).

Duas famílias de atributos, extraídas em momentos DIFERENTES do pipeline:

  - Atributos de ESTILO/SUPERFÍCIE (extract_style_features): calculados
    sobre o texto ANTES da limpeza (seção 6.3), pois dependem de sinais que
    a limpeza remove de propósito (maiúsculas, emojis, pontuação repetida,
    alongamento de caracteres tipo "muitooooo").
  - Atributos de CONTEÚDO/ESTRUTURA (extract_content_features): calculados
    sobre o texto DEPOIS da limpeza, pois dependem do conteúdo linguístico
    já normalizado (contagens, riqueza lexical, pronomes, legibilidade).

Uso (ver src/exploration/build_and_explore.py):
    df = build_dataset(config)
    df = extract_style_features(df)          # logo após consolidar, antes de limpar
    df, report, _ = clean_dataframe(df, config)
    df = extract_content_features(df)        # logo após limpar
    df = extract_pos_features(df)            # por último — etapa mais lenta (spaCy)

Limitação documentada: "seu/sua/seus/suas" são ambíguos entre 2ª pessoa
(tratamento formal "você") e 3ª pessoa (posse de terceiro) em português —
foram classificados como 3ª pessoa por simplicidade, seguindo a convenção
mais comum nesse tipo de análise, mas é uma fonte de ruído a mencionar caso
o atributo seja usado nos resultados.

Adições (10/08/2026), pesquisadas na literatura antes de implementar:

  - Palavras funcionais (artigos, preposições, conjunções): identificadas
    em Schler:2006 e nas edições do PAN (ligado a rangel:2013) como um dos
    marcadores de estilo mais robustos em author profiling, por serem
    menos dependentes de tópico do que palavras de conteúdo. As categorias
    seguem o esquema conceitual do LIWC/pennebaker:2003 (pronomes por
    pessoa, artigos, preposições, conjunções), mas com vocabulário livre
    — o léxico LIWC2015pt é proprietário (licença paga em liwc.net) e
    NÃO foi usado aqui.
  - Índices de legibilidade de Flesch adaptados ao português (Martins,
    Ghiraldelo, Nunes & Oliveira Jr., 1996): Flesch-Kincaid (estima anos
    de escolaridade) e Facilidade de Leitura de Flesch (escala 0-100).
    [CORRIGIDO 13/08/2026: o intercepto da Facilidade de Leitura estava
    errado — usava 206.835 (fórmula original em inglês) em vez de 248.835
    (adaptação real de Martins et al. 1996). Ver docs/fundamentacao_atributos.md.]
  - Taxa de desvio ortográfico (oov_rate): proporção de palavras fora do
    dicionário, categoria de atributo usada no PAN — calculada via
    `pyspellchecker` (dicionário pt) quando a biblioteca está instalada;
    pulada com aviso caso contrário (mesmo padrão de fallback do
    langdetect em src/cleaning/clean_text.py).

Adições (13/08/2026) — atributos "baratos" (regex, sem dependência externa)
mais o léxico de sentimento aberto, buscando o máximo de atributos possível
para depois avaliar quais realmente ajudam (ver src/features/evaluate_features.py,
a construir):

  - Negação, intensificadores (+ sufixo -íssimo), diminutivos (-inho/-inha,
    com lista de exceções para palavras lexicalizadas tipo "caminho",
    "sozinho" que não são diminutivo semântico), palavra longa (>6
    caracteres, proxy grosseiro de complexidade lexical) e diversidade de
    pontuação (vírgula, ponto-e-vírgula/dois-pontos por 100 palavras, proxy
    de formalidade sintática) — mesmo esquema conceitual do LIWC, vocabulário
    livre.
  - Polaridade de sentimento: OpLexicon v3.0 (Souza & Vieira, 2012),
    léxico ABERTO de polaridade para português (distinto do LIWC, que é
    proprietário) — https://github.com/marlovss/OpLexicon. Calcula
    sentiment_polarity_mean (média das polaridades -1/0/1 das palavras
    reconhecidas) e sentiment_coverage_ratio (proporção de palavras do
    texto cobertas pelo léxico). Arquivo do léxico NÃO fica no repo (ver
    .gitignore) — precisa ser baixado localmente em
    data/lexicons/lexico_v3.0.txt; se ausente, os dois atributos ficam
    com valor None (mesmo padrão de fallback do pyspellchecker), sem
    quebrar o pipeline.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    from spellchecker import SpellChecker
    _SPELL_PT = SpellChecker(language="pt")
    HAS_SPELLCHECKER = True
except Exception:
    HAS_SPELLCHECKER = False


def _load_oplexicon(path: Path) -> dict:
    """
    Carrega o OpLexicon v3.0 (Souza & Vieira, 2012) — léxico de polaridade
    ABERTO para português (não é o LIWC, que é proprietário/pago). Formato
    de cada linha: palavra,classe_gramatical,polaridade,revisado — usamos
    só palavra e polaridade (-1/0/1). Se o arquivo não existir, retorna {}
    e o resto do módulo trata como "léxico indisponível" (mesmo padrão de
    fallback do pyspellchecker acima): os atributos de sentimento ficam
    com valor None em vez de quebrar o pipeline.

    Arquivo NÃO incluído no repositório (ver .gitignore) — baixar com:
        mkdir -p data/lexicons && curl -o data/lexicons/lexico_v3.0.txt \
          https://raw.githubusercontent.com/marlovss/OpLexicon/main/lexico_v3.0.txt
    """
    lexicon = {}
    if not path.exists():
        return lexicon
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            word, polarity = parts[0].strip().lower(), parts[2].strip()
            try:
                polarity = int(polarity)
            except ValueError:
                continue
            if word and word not in lexicon:  # mantém a primeira ocorrência (classe gramatical mais frequente costuma vir primeiro)
                lexicon[word] = polarity
    return lexicon


_OPLEXICON_PATH = Path("data/lexicons/lexico_v3.0.txt")
_SENTIMENT_LEXICON = _load_oplexicon(_OPLEXICON_PATH)
HAS_SENTIMENT_LEXICON = len(_SENTIMENT_LEXICON) > 0

try:
    import spacy
    # parser/ner/lemmatizer desligados: não usamos árvore de dependência
    # nem NER, e o lematizador do pt_core_news_sm não é necessário — POS
    # (pos_) e Tense vêm do morphologizer + attribute_ruler, que ficam
    # ativos. Isso acelera bastante o processamento em ~233 mil linhas.
    _NLP_PT = spacy.load("pt_core_news_sm", disable=["parser", "ner", "lemmatizer"])
    HAS_SPACY = True
except Exception:
    HAS_SPACY = False

# ---------------------------------------------------------------------------
# Atributos de estilo/superfície (texto BRUTO, antes da limpeza)
# ---------------------------------------------------------------------------

_EMOJI_COUNT_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF"
    "]"
)

# 3+ repetições da mesma letra seguida (ex.: "muitooooo", "showwww")
_ELONGATION_RE = re.compile(r"([a-zA-ZÀ-ÿ])\1{2,}")

# Marcadores de risada em português: kkk/kk, rs/rsrs, haha/kaka etc.
_LAUGHTER_RE = re.compile(r"\b(?:kk+|[ha]{4,}|rs+|kaka+)\b", flags=re.IGNORECASE)

_QUESTION_RE = re.compile(r"\?")


def _uppercase_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    upper = sum(1 for c in letters if c.isupper())
    return upper / len(letters)


def _is_all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 3:  # texto curto demais pra ser conclusivo
        return False
    return all(c.isupper() for c in letters)


def extract_style_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """
    Atributos de estilo/ortografia calculados sobre o texto ANTES da
    limpeza (seção 6.3) — dependem de sinais que a limpeza remove
    (maiúsculas viram indistinguíveis após lowercase eventual, emojis e
    pontuação repetida são removidos).
    """
    t0 = time.perf_counter()
    df = df.copy()
    text = df[text_col].astype(str)
    n_words = text.str.split().str.len().clip(lower=1)  # evita divisão por zero

    df["uppercase_ratio"] = text.map(_uppercase_ratio)
    df["is_all_caps"] = text.map(_is_all_caps)
    df["exclamation_rate"] = text.str.count("!") / n_words * 100
    df["question_rate"] = text.map(lambda t: len(_QUESTION_RE.findall(t))) / n_words * 100
    df["elongation_count"] = text.map(lambda t: len(_ELONGATION_RE.findall(t)))
    df["laughter_marker"] = text.map(lambda t: bool(_LAUGHTER_RE.search(t)))
    df["emoji_count"] = text.map(lambda t: len(_EMOJI_COUNT_RE.findall(t)))

    print(f"  ⏱️  Atributos de estilo (pré-limpeza): {time.perf_counter() - t0:.1f}s")
    return df


# ---------------------------------------------------------------------------
# Atributos de conteúdo/estrutura (texto LIMPO, depois da limpeza)
# ---------------------------------------------------------------------------

# Pronomes em português (cobre variantes PT-BR/PT-PT e registro informal).
# "o/a/os/as" foram DELIBERADAMENTE excluídos da 3ª pessoa: em português
# são, na esmagadora maioria das ocorrências, artigos definidos, não
# pronomes — incluí-los mediria frequência de artigo, não de pronome.
_PRONOMES_1A = {
    "eu", "me", "mim", "comigo", "meu", "minha", "meus", "minhas",
    "nós", "nos", "conosco", "nosso", "nossa", "nossos", "nossas",
}
_PRONOMES_2A = {
    "tu", "te", "ti", "contigo", "teu", "tua", "teus", "tuas",
    "você", "vc", "vcs", "vocês", "voces", "vosso", "vossa", "vossos", "vossas",
}
_PRONOMES_3A = {
    "ele", "ela", "eles", "elas", "se", "si", "consigo",
    "seu", "sua", "seus", "suas",  # ambíguo com 2ª pessoa formal — ver limitação no topo do arquivo
    "lhe", "lhes", "dele", "dela", "deles", "delas",
}

# Palavras funcionais — categorias gramaticais fechadas do português,
# vocabulário de domínio público (gramática normativa), não o léxico
# proprietário do LIWC. "a"/"o"/"os"/"as" ficam só em ARTIGOS (não
# duplicados em pronomes nem preposições) para evitar dupla contagem.
_ARTIGOS = {"o", "a", "os", "as", "um", "uma", "uns", "umas"}

_PREPOSICOES = {
    "ante", "após", "até", "com", "contra", "de", "desde", "em", "entre",
    "para", "perante", "por", "sem", "sob", "sobre", "trás",
    # formas contraídas (preposição + artigo/pronome)
    "do", "da", "dos", "das", "no", "na", "nos", "nas",
    "ao", "aos", "à", "às", "pelo", "pela", "pelos", "pelas",
    "num", "numa", "nuns", "numas", "dum", "duma", "duns", "dumas",
}

_CONJUNCOES = {
    "e", "mas", "ou", "porém", "contudo", "todavia", "entretanto", "logo",
    "portanto", "pois", "porque", "que", "se", "quando", "embora",
    "conforme", "como", "enquanto", "caso", "assim", "então", "senão",
    "nem", "ora", "seja", "já",
}

_NEGACAO = {"não", "nao", "nunca", "jamais", "nem", "nenhum", "nenhuma", "nada", "ninguém", "ninguem"}

_INTENSIFICADORES = {
    "muito", "muita", "muitos", "muitas", "super", "mega", "ultra",
    "bastante", "extremamente", "totalmente", "completamente",
    "demais", "tão", "tao", "bem", "tremendamente",
}
_INTENSIFIER_SUFFIX_RE = re.compile(r"\w+íssim[oa]s?$", flags=re.IGNORECASE)  # ex.: ótimíssimo

# Sufixo diminutivo (-inho/-inha/-zinho/-zinha). Limitação documentada:
# algumas palavras lexicalizadas terminam em -inho/-inha sem serem
# diminutivos produtivos (ex.: "caminho", "vizinho", "carinho", "sozinho",
# "cozinha") — mantidas numa lista de exclusão para reduzir falso positivo,
# mas a lista não é exaustiva.
_DIMINUTIVO_RE = re.compile(r"\w+zinh[oa]s?$|\w{3,}inh[oa]s?$", flags=re.IGNORECASE)
_DIMINUTIVO_EXCECOES = {
    "caminho", "caminhos", "vizinho", "vizinhos", "vizinha", "vizinhas",
    "carinho", "carinhos", "sozinho", "sozinha", "sozinhos", "sozinhas",
    "cozinha", "cozinhas", "ninho", "ninhos", "espinho", "espinhos",
    "moinho", "moinhos", "pinho", "pinhos", "padrinho", "padrinhos",
    "sobrinho", "sobrinhos", "sobrinha", "sobrinhas", "golfinho", "golfinhos",
}

_VOGAIS_RE = re.compile(r"[aeiouAEIOUáéíóúÁÉÍÓÚâêîôÂÊÎÔãõÃÕ]+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_WORD_ALPHA_RE = re.compile(r"^[a-zA-ZÀ-ÿ]+$")
_LONG_WORD_MIN_CHARS = 6


def _pronoun_ratio(words: list, pronoun_set: set) -> float:
    if not words:
        return 0.0
    count = sum(1 for w in words if w.lower() in pronoun_set)
    return count / len(words)


def _syllable_proxy(word: str) -> int:
    """Aproxima o nº de sílabas contando grupos vocálicos consecutivos."""
    return max(1, len(_VOGAIS_RE.findall(word)))


def _ttr(words: list) -> float:
    """Type-token ratio: riqueza vocabular (schler:2006)."""
    if not words:
        return 0.0
    lw = [w.lower() for w in words]
    return len(set(lw)) / len(lw)


def _hapax_ratio(words: list) -> float:
    """Proporção de palavras que aparecem só uma vez no próprio texto."""
    if not words:
        return 0.0
    lw = [w.lower() for w in words]
    counts = Counter(lw)
    hapax = sum(1 for c in counts.values() if c == 1)
    return hapax / len(lw)


def _flesch_reading_ease_pt(avg_sentence_length: float, avg_syllables_per_word: float) -> float:
    """
    Índice de Facilidade de Leitura de Flesch, adaptado ao português por
    Martins, Ghiraldelo, Nunes & Oliveira Jr. (1996). Escala 0-100:
    60-70 = padrão, valores maiores = texto mais fácil.

    CORREÇÃO (13/08/2026): o intercepto estava 206.835 (o do Flesch
    ORIGINAL EM INGLÊS) — corrigido para 248.835, que é o valor da
    adaptação brasileira de fato (confirmado em duas fontes independentes
    que citam Martins et al. 1996 diretamente; a página do Goldim/UFRGS
    citada antes reproduz a fórmula em inglês só com rótulos traduzidos,
    não é a adaptação — atribuição errada minha). As inclinações (1.015 e
    84.6) já estavam certas nas duas versões, só o intercepto muda.
    Ver docs/fundamentacao_atributos.md para o histórico completo.
    """
    return 248.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)


def _flesch_kincaid_grade_pt(avg_sentence_length: float, avg_syllables_per_word: float) -> float:
    """
    Índice de Legibilidade de Flesch-Kincaid, aplicado ao português
    (Martins et al. 1996 / Goldim-UFRGS). Estima anos de escolaridade
    necessários para compreender o texto (6-10 = considerado efetivo).
    """
    return (0.39 * avg_sentence_length) + (11.8 * avg_syllables_per_word) - 15.59


def _intensifier_ratio(words: list) -> float:
    """Proporção de intensificadores (palavras da lista + sufixo -íssimo)."""
    if not words:
        return 0.0
    count = sum(
        1 for w in words
        if w.lower() in _INTENSIFICADORES or _INTENSIFIER_SUFFIX_RE.match(w)
    )
    return count / len(words)


def _diminutive_ratio(words: list) -> float:
    """Proporção de palavras com sufixo diminutivo (-inho/-inha/-zinho/-zinha)."""
    if not words:
        return 0.0
    count = 0
    for w in words:
        wl = w.lower()
        if wl in _DIMINUTIVO_EXCECOES:
            continue
        if _DIMINUTIVO_RE.match(wl):
            count += 1
    return count / len(words)


def _long_word_ratio(words: list) -> float:
    """Proporção de palavras com mais de _LONG_WORD_MIN_CHARS caracteres."""
    if not words:
        return 0.0
    count = sum(1 for w in words if len(w) > _LONG_WORD_MIN_CHARS)
    return count / len(words)


def _oov_rate(words: list) -> float | None:
    """
    Proporção de palavras fora do dicionário (desvio ortográfico/norma
    padrão) — categoria de atributo usada no PAN (author profiling).
    Ignora tokens puramente numéricos/pontuação (não são "erros").
    Retorna None se o pyspellchecker não estiver disponível.
    """
    if not HAS_SPELLCHECKER:
        return None
    alpha_words = [w.lower() for w in words if _WORD_ALPHA_RE.match(w)]
    if not alpha_words:
        return 0.0
    misspelled = _SPELL_PT.unknown(alpha_words)
    return len(misspelled) / len(alpha_words)


def _sentiment_polarity_mean(words: list) -> float | None:
    """
    Polaridade média (OpLexicon: -1 negativo, 0 neutro, 1 positivo) das
    palavras do texto que aparecem no léxico. None se o léxico não foi
    carregado; 0.0 se carregado mas nenhuma palavra do texto bateu.
    """
    if not HAS_SENTIMENT_LEXICON:
        return None
    scores = [_SENTIMENT_LEXICON[w.lower()] for w in words if w.lower() in _SENTIMENT_LEXICON]
    return (sum(scores) / len(scores)) if scores else 0.0


def _sentiment_coverage_ratio(words: list) -> float | None:
    """Proporção de palavras do texto encontradas no léxico de sentimento."""
    if not HAS_SENTIMENT_LEXICON:
        return None
    if not words:
        return 0.0
    hits = sum(1 for w in words if w.lower() in _SENTIMENT_LEXICON)
    return hits / len(words)


def extract_content_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """
    Atributos de conteúdo/estrutura calculados sobre o texto DEPOIS da
    limpeza — dependem do conteúdo linguístico já normalizado.
    """
    t0 = time.perf_counter()
    df = df.copy()
    text = df[text_col].astype(str)
    words_series = text.str.split()

    df["n_chars"] = text.str.len()
    df["n_words"] = words_series.str.len()
    df["n_sentences"] = text.map(
        lambda t: max(1, len([s for s in _SENTENCE_SPLIT_RE.split(t) if s.strip()]))
    )
    df["avg_word_length"] = df["n_chars"] / df["n_words"].clip(lower=1)
    df["avg_sentence_length"] = df["n_words"] / df["n_sentences"].clip(lower=1)

    df["type_token_ratio"] = words_series.map(_ttr)
    df["hapax_ratio"] = words_series.map(_hapax_ratio)

    df["first_person_ratio"] = words_series.map(lambda w: _pronoun_ratio(w, _PRONOMES_1A))
    df["second_person_ratio"] = words_series.map(lambda w: _pronoun_ratio(w, _PRONOMES_2A))
    df["third_person_ratio"] = words_series.map(lambda w: _pronoun_ratio(w, _PRONOMES_3A))

    # Palavras funcionais (artigos, preposições, conjunções) — Schler:2006 / PAN
    df["article_ratio"] = words_series.map(lambda w: _pronoun_ratio(w, _ARTIGOS))
    df["preposition_ratio"] = words_series.map(lambda w: _pronoun_ratio(w, _PREPOSICOES))
    df["conjunction_ratio"] = words_series.map(lambda w: _pronoun_ratio(w, _CONJUNCOES))

    # Negação, intensificadores, diminutivos, palavras longas
    df["negation_ratio"] = words_series.map(lambda w: _pronoun_ratio(w, _NEGACAO))
    df["intensifier_ratio"] = words_series.map(_intensifier_ratio)
    df["diminutive_ratio"] = words_series.map(_diminutive_ratio)
    df["long_word_ratio"] = words_series.map(_long_word_ratio)

    # Diversidade de pontuação (marcadores de formalidade) — por 100 palavras
    df["comma_rate"] = text.str.count(",") / df["n_words"].clip(lower=1) * 100
    df["semicolon_colon_rate"] = (
        (text.str.count(";") + text.str.count(":")) / df["n_words"].clip(lower=1) * 100
    )

    df["avg_syllables_per_word"] = words_series.map(
        lambda ws: (sum(_syllable_proxy(w) for w in ws) / len(ws)) if ws else 0.0
    )

    # Legibilidade adaptada ao português (Martins et al. 1996 / Goldim-UFRGS).
    # As funções fazem só aritmética, então funcionam vetorizadas passando
    # as colunas direto (bem mais rápido que .apply(axis=1) em 233 mil linhas).
    df["flesch_reading_ease_pt"] = _flesch_reading_ease_pt(
        df["avg_sentence_length"], df["avg_syllables_per_word"]
    )
    df["flesch_kincaid_grade_pt"] = _flesch_kincaid_grade_pt(
        df["avg_sentence_length"], df["avg_syllables_per_word"]
    )

    # Desvio ortográfico (PAN) — None em toda a coluna se pyspellchecker
    # não estiver instalado (ver aviso impresso abaixo).
    df["oov_rate"] = words_series.map(_oov_rate)

    # Sentimento (OpLexicon v3.0, Souza & Vieira 2012) — None se o léxico
    # não foi baixado localmente (ver aviso impresso abaixo).
    df["sentiment_polarity_mean"] = words_series.map(_sentiment_polarity_mean)
    df["sentiment_coverage_ratio"] = words_series.map(_sentiment_coverage_ratio)

    print(f"  ⏱️  Atributos de conteúdo (pós-limpeza): {time.perf_counter() - t0:.1f}s")
    if not HAS_SPELLCHECKER:
        print("  ⚠️  pyspellchecker não instalado — oov_rate ficará vazio "
              "(pip install pyspellchecker)")
    if not HAS_SENTIMENT_LEXICON:
        print(f"  ⚠️  Léxico OpLexicon não encontrado em '{_OPLEXICON_PATH}' — "
              "sentiment_polarity_mean/sentiment_coverage_ratio ficarão vazios. "
              "Baixar com:\n"
              "      mkdir -p data/lexicons && curl -o data/lexicons/lexico_v3.0.txt "
              "https://raw.githubusercontent.com/marlovss/OpLexicon/main/lexico_v3.0.txt")
    return df


# ---------------------------------------------------------------------------
# Atributos de POS e orientação temporal (spaCy) — pedido explícito do
# orientador de testar a hipótese (pennebaker:2003) de que idade se associa
# a maior orientação para o futuro/passado na fala. TRATADA COMO HIPÓTESE A
# TESTAR, não como premissa: os números abaixo são para a avaliação de
# correlação com idade real (src/features/evaluate_features.py, a construir),
# não uma conclusão já assumida.
#
# Limitação metodológica importante: em português, o futuro tem DUAS formas
# — sintética ("farei", rara em registro informal/falado) e perifrástica
# ("vou fazer", dominante na fala e em textos informais). Um atributo que
# só contasse Tense=Fut (morfológico) subestimaria muito a orientação para o
# futuro em fontes informais (CHILDES-PT, B2W) e superestimaria em fontes
# mais formais/escritas — ou seja, viraria mais um proxy de REGISTRO/FONTE
# do que de idade, repetindo o problema do confundimento classe-fonte já
# documentado. Por isso, futuro_ratio soma as duas construções.
# ---------------------------------------------------------------------------

_IR_PRESENTE = {"vou", "vais", "vai", "vamos", "vão", "vao"}  # "ir" no presente — marcador do futuro perifrástico


def _pos_tense_features(doc) -> dict:
    """Conta POS de conteúdo e tempos verbais em um Doc do spaCy já processado."""
    tokens = [t for t in doc if not t.is_space and not t.is_punct]
    n = len(tokens)
    result = {
        "noun_ratio": 0.0, "verb_ratio": 0.0, "adj_ratio": 0.0, "adv_ratio": 0.0,
        "past_tense_ratio": 0.0, "present_tense_ratio": 0.0, "future_tense_ratio": 0.0,
    }
    if n == 0:
        return result

    pos_counts = Counter(t.pos_ for t in tokens)
    result["noun_ratio"] = pos_counts.get("NOUN", 0) / n
    result["verb_ratio"] = (pos_counts.get("VERB", 0) + pos_counts.get("AUX", 0)) / n
    result["adj_ratio"] = pos_counts.get("ADJ", 0) / n
    result["adv_ratio"] = pos_counts.get("ADV", 0) / n

    n_past = n_pres = n_fut = 0
    n_verb_forms = 0
    for i, t in enumerate(tokens):
        is_verbal = t.pos_ in ("VERB", "AUX")
        tense = t.morph.get("Tense")
        tense = tense[0] if tense else None

        # futuro perifrástico: "vou/vai/..." (presente de "ir") + infinitivo logo a seguir
        if t.text.lower() in _IR_PRESENTE and tense == "Pres":
            nxt = tokens[i + 1] if i + 1 < n else None
            if nxt is not None and nxt.pos_ == "VERB" and nxt.morph.get("VerbForm") == ["Inf"]:
                n_fut += 1
                n_verb_forms += 1
                continue  # não conta "vou" de novo como presente abaixo

        if is_verbal and tense is not None:
            n_verb_forms += 1
            if tense == "Past":
                n_past += 1
            elif tense == "Pres":
                n_pres += 1
            elif tense == "Fut":
                n_fut += 1

    if n_verb_forms > 0:
        result["past_tense_ratio"] = n_past / n_verb_forms
        result["present_tense_ratio"] = n_pres / n_verb_forms
        result["future_tense_ratio"] = n_fut / n_verb_forms

    return result


def extract_pos_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """
    Atributos de classe gramatical (POS) e tempo verbal via spaCy
    (pt_core_news_sm), sobre o texto LIMPO. Roda por último no pipeline —
    é a etapa mais lenta (processamento por rede neural pequena, mas ainda
    assim ordens de magnitude mais lento que regex/dicionário) — por isso
    usa nlp.pipe em lote e imprime progresso a cada 20 mil linhas.

    Se o modelo pt_core_news_sm não estiver instalado, todas as colunas
    ficam com None (mesmo padrão de fallback do pyspellchecker/OpLexicon)
    em vez de quebrar o pipeline.
    """
    t0 = time.perf_counter()
    df = df.copy()
    new_cols = [
        "noun_ratio", "verb_ratio", "adj_ratio", "adv_ratio",
        "past_tense_ratio", "present_tense_ratio", "future_tense_ratio",
    ]

    if not HAS_SPACY:
        print("  ⚠️  spaCy/pt_core_news_sm não instalado — atributos de POS/tempo "
              "verbal ficarão vazios (pip install spacy && "
              "python -m spacy download pt_core_news_sm)")
        for col in new_cols:
            df[col] = None
        return df

    texts = df[text_col].astype(str).tolist()
    n_total = len(texts)
    rows = []
    for i, doc in enumerate(_NLP_PT.pipe(texts, batch_size=256)):
        rows.append(_pos_tense_features(doc))
        if (i + 1) % 20_000 == 0:
            elapsed = time.perf_counter() - t0
            print(f"    ...{i + 1:,}/{n_total:,} linhas processadas ({elapsed:.0f}s)")

    feats_df = pd.DataFrame(rows, index=df.index)
    for col in new_cols:
        df[col] = feats_df[col]

    print(f"  ⏱️  Atributos de POS/tempo verbal (spaCy): {time.perf_counter() - t0:.1f}s")
    return df


# Lista central dos atributos gerados por este módulo — usada por
# build_and_explore.py para separar o dataset público (Tabela 1) dos
# atributos de engenharia, e para a análise exploratória comparativa.
FEATURE_COLUMNS = [
    # estilo/superfície (pré-limpeza)
    "uppercase_ratio", "is_all_caps", "exclamation_rate", "question_rate",
    "elongation_count", "laughter_marker", "emoji_count",
    # conteúdo/estrutura (pós-limpeza)
    "n_chars", "n_words", "n_sentences", "avg_word_length", "avg_sentence_length",
    "type_token_ratio", "hapax_ratio",
    "first_person_ratio", "second_person_ratio", "third_person_ratio",
    "article_ratio", "preposition_ratio", "conjunction_ratio",
    "negation_ratio", "intensifier_ratio", "diminutive_ratio", "long_word_ratio",
    "comma_rate", "semicolon_colon_rate",
    "avg_syllables_per_word", "flesch_reading_ease_pt", "flesch_kincaid_grade_pt",
    "oov_rate", "sentiment_polarity_mean", "sentiment_coverage_ratio",
    # POS e tempo verbal (spaCy, pós-limpeza — etapa mais lenta, roda por último)
    "noun_ratio", "verb_ratio", "adj_ratio", "adv_ratio",
    "past_tense_ratio", "present_tense_ratio", "future_tense_ratio",
]
