"""
scripts/exploratorio/testar_limiar_tokens.py

Testa o impacto de diferentes limites de tokens (mínimo fixo em 3 — igual
já está na seção 6.3/config.yaml — máximo 100 vs 120) no dataset, contando
tokens de verdade via tokenizador do spaCy, sobre o texto já normalizado
pra modelagem (sem pontuação, emoji ou marcadores de risada tipo "kkk").

Não decide nada sozinho — só reporta quantas entradas cada combinação
manteria, por fonte, pra decidir o limiar com dado na mão (mesmo padrão
usado antes pro limiar do filtro de idioma).

Script histórico: a decisão tomada aqui (min=3, max=100) já está em vigor
desde 18/09/2026 como critério único do pipeline, aplicado via
count_real_tokens() em src/cleaning/clean_text.py (etapa de limpeza) e
reaplicado em src/modeling/tokenize_for_model.py (etapa de modelagem,
sobre o texto já sem pontuação/emoji/risada). Mantido aqui como registro
de como o limiar foi calibrado.

Uso:
    python scripts/exploratorio/testar_limiar_tokens.py

Lê: data/final/textage_pt.csv (dataset público já limpo pela seção 6.3)
Gera: outputs/results/dataset/contagem_tokens_modelo.csv (auditoria, com a
contagem de tokens de cada linha)
"""

import re
import time
from pathlib import Path

import pandas as pd
import spacy

# Reaproveita os mesmos padrões já usados em extract_features.py, pra ficar
# consistente com o resto do projeto.
_LAUGHTER_RE = re.compile(r"\b(?:kk+|[ha]{4,}|rs+|kaka+)\b", flags=re.IGNORECASE)
_PUNCT_RE = re.compile(r"[.,!?;:()\"'\-]")
_MULTI_SPACE = re.compile(r"\s+")


def normalize_for_tokens(text: str) -> str:
    """Tira marcador de risada e pontuação — a limpeza extra pedida pelo
    orientador especificamente pra gerar os tokens que entram no modelo
    (o texto usado na análise exploratória continua com pontuação/risada,
    isso aqui é só pra essa etapa)."""
    text = _LAUGHTER_RE.sub(" ", str(text))
    text = _PUNCT_RE.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


def main():
    t_start = time.perf_counter()

    in_path = Path("data/final/textage_pt.csv")
    if not in_path.exists():
        raise FileNotFoundError(f"'{in_path}' não encontrado. Rode antes build_and_explore.py.")

    print(f"📂 Carregando '{in_path}'...")
    df = pd.read_csv(in_path, low_memory=False)
    print(f"  {len(df):,} linhas")

    print("🔤 Normalizando (tirando pontuação/emoji/risada) e tokenizando com spaCy...")
    t0 = time.perf_counter()
    texts_norm = df["text"].astype(str).map(normalize_for_tokens)

    # nlp.tokenizer.pipe usa SÓ o tokenizador (sem POS/parser/etc.) — muito
    # mais rápido que o pipeline completo, já que aqui só queremos contar.
    nlp = spacy.load("pt_core_news_sm")
    n_tokens = [
        sum(1 for t in doc if not t.is_space)
        for doc in nlp.tokenizer.pipe(texts_norm, batch_size=256)
    ]
    df["n_tokens_modelo"] = n_tokens
    print(f"  ⏱️  {time.perf_counter() - t0:.1f}s")

    out_path = Path("outputs/results/dataset/contagem_tokens_modelo.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df[["text", "source", "underage", "n_tokens_modelo"]].to_csv(out_path, index=False)
    print(f"💾 {out_path} (auditoria, com a contagem por linha)")

    total_by_source = df.groupby("source").size()

    for max_tok in (100, 120):
        mask = (df["n_tokens_modelo"] >= 3) & (df["n_tokens_modelo"] <= max_tok)
        kept = df[mask]
        print(f"\n📐 min=3, max={max_tok}")
        print(f"  Mantidas: {len(kept):,} / {len(df):,} ({len(kept) / len(df) * 100:.1f}%)")
        print(f"  Descartadas: {len(df) - len(kept):,}")
        print("  Por fonte:")
        kept_by_source = kept.groupby("source").size()
        for src in total_by_source.index:
            t = total_by_source[src]
            k = kept_by_source.get(src, 0)
            print(f"    {src:22s}: {k:>7,} / {t:>7,} mantidas ({k / t * 100:5.1f}%)")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
