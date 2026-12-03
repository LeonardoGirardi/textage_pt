"""
src/modeling/tokenize_for_model.py

Prepara o texto especificamente para entrada do MODELO — pedido do
orientador: "trabalhar exclusivamente com tokens", com pontuação, emoji e
marcadores de risada ("kkk", "rs", "haha") removidos, e um filtro de
comprimento por contagem real de tokens (spaCy), não mais por contagem
ingênua de palavras via espaço em branco.

IMPORTANTE — isso é uma etapa separada da limpeza da seção 6.3
(src/cleaning/clean_text.py), que roda só na preparação dos splits de
modelagem (ver src/modeling/split_data.py), depois do dataset já
limpo/preparado. Desde a unificação do filtro de comprimento (18/09/2026,
pedido do orientador), clean_text.py já filtra por contagem REAL de
tokens via spaCy (min=3, max=100) sobre "text" — o filtro aqui embaixo
sobre "text_model" é reaplicado porque remover pontuação/emoji/risada
pode encurtar uma entrada um pouco mais (raro cruzar de novo os limites,
mas acontece). Ambos usam a mesma função count_real_tokens() (ver
src/cleaning/clean_text.py) — não há mais contagem ingênua por
str.split() em nenhum ponto do pipeline.

Duas colunas de texto ficam disponíveis nos arquivos finais de modelagem:
  - "text"       — natural, COM pontuação/emoji — para os transformers
                    (BERTimbau, mDeBERTa), que são pré-treinados em texto
                    natural e tendem a piorar se a pontuação for removida
                    antes do próprio tokenizador deles.
  - "text_model" — só tokens de conteúdo, sem pontuação/emoji/risada —
                    para o baseline clássico (TF-IDF), que se beneficia de
                    vocabulário mais limpo.

Limiar de comprimento calibrado empiricamente (ver
scripts/exploratorio/testar_limiar_tokens.py): mínimo 3 tokens (igual à seção 6.3),
máximo 100 — testado contra 120 e a diferença era desprezível (720
entradas no total, 14 no CHILDES-PT), então ficou o valor mais simples.
Achado documentado: o CHILDES-PT perde ~22,6% das entradas nesse filtro
(bem mais que as outras fontes) — não é bug, é a contagem de tokens real
(pós-remoção de pontuação) revelando que várias entradas curtas não tinham
de fato 3 tokens de conteúdo, só pareciam ter pela contagem ingênua
anterior.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.cleaning.clean_text import count_real_tokens  # noqa: E402

_LAUGHTER_RE = re.compile(r"\b(?:kk+|[ha]{4,}|rs+|kaka+)\b", flags=re.IGNORECASE)
_PUNCT_RE = re.compile(r"[.,!?;:()\"'\-]")
_MULTI_SPACE = re.compile(r"\s+")

MIN_TOKENS = 3
MAX_TOKENS = 100


def normalize_for_tokens(text: str) -> str:
    """Remove marcador de risada e pontuação — texto pronto pro TF-IDF."""
    text = _LAUGHTER_RE.sub(" ", str(text))
    text = _PUNCT_RE.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


def prepare_model_text(
    df: pd.DataFrame,
    text_col: str = "text",
    min_tokens: int = MIN_TOKENS,
    max_tokens: int = MAX_TOKENS,
) -> pd.DataFrame:
    """
    Adiciona "text_model" (normalizado) e "n_tokens_model" (contagem real
    via tokenizador do spaCy), e filtra linhas fora de [min_tokens,
    max_tokens]. Retorna um novo DataFrame (não modifica o original).
    """
    t0 = time.perf_counter()
    df = df.copy()

    df["text_model"] = df[text_col].astype(str).map(normalize_for_tokens)
    df["n_tokens_model"] = count_real_tokens(df["text_model"])

    total_by_source = df.groupby("source").size()
    mask = (df["n_tokens_model"] >= min_tokens) & (df["n_tokens_model"] <= max_tokens)
    kept = df[mask].reset_index(drop=True)
    kept_by_source = kept.groupby("source").size()

    print(f"  🔤 Preparo de tokens pro modelo: min={min_tokens}, max={max_tokens}")
    print(f"    Mantidas: {len(kept):,} / {len(df):,} ({len(kept) / len(df) * 100:.1f}%)")
    for src in total_by_source.index:
        t = total_by_source[src]
        k = kept_by_source.get(src, 0)
        print(f"      {src:22s}: {k:>7,} / {t:>7,} ({k / t * 100:5.1f}%)")
    print(f"  ⏱️  {time.perf_counter() - t0:.1f}s")

    return kept
