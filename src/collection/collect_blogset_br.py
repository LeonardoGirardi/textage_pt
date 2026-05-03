"""
src/collection/collect_blogset_br.py

Coleta posts do BlogSet-BR segmentados em sentenças.
Fonte: https://huggingface.co/datasets/thegoodfellas/blogset-br
"""

import re
from pathlib import Path
import pandas as pd

MIN_WORDS  = 5
MAX_WORDS  = 80
MAX_ROWS   = 200_000
CHUNK_SIZE = 50_000

try:
    from datasets import load_dataset
    HAS_HF = True
except ImportError:
    HAS_HF = False


def segment_into_sentences(text: str) -> list[str]:
    """Segmenta texto em sentenças por pontuação."""
    text = re.sub(r'\s+', ' ', str(text)).strip()
    sentences = re.split(r'(?<=[.!?])\s+', text)
    result = []
    for s in sentences:
        s = s.strip()
        words = s.split()
        if MIN_WORDS <= len(words) <= MAX_WORDS:
            result.append(s)
    return result


def collect_blogset_br(output_path: str = "data/processed/blogset_br.csv") -> pd.DataFrame:
    if not HAS_HF:
        print("⚠️  Execute: pip install datasets")
        return pd.DataFrame()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    print("⬇️  Carregando BlogSet-BR do cache...")
    print(f"   MAX_ROWS={MAX_ROWS:,} posts | segmentando em sentenças (5–{MAX_WORDS} palavras)")

    ds = load_dataset("thegoodfellas/blogset-br", split="train", streaming=True)

    chunk_sentences = []
    posts_processed = 0
    total_saved     = 0
    first_chunk     = True

    for row in ds:
        if posts_processed >= MAX_ROWS:
            break

        text = str(row.get("text", "")).strip()
        sentences = segment_into_sentences(text)
        chunk_sentences.extend(sentences)
        posts_processed += 1

        if len(chunk_sentences) >= CHUNK_SIZE:
            _save_chunk(chunk_sentences, out, first_chunk)
            total_saved  += len(chunk_sentences)
            first_chunk   = False
            chunk_sentences = []
            print(f"  ✓ {posts_processed:,} posts | {total_saved:,} sentenças salvas")

    # salva restante
    if chunk_sentences:
        _save_chunk(chunk_sentences, out, first_chunk)
        total_saved += len(chunk_sentences)

    print(f"\n{'='*50}")
    print(f"Posts processados  : {posts_processed:,}")
    print(f"Sentenças geradas  : {total_saved:,}")
    print(f"Média por post     : {total_saved/posts_processed:.1f} sentenças")
    print(f"Label              : underage=False")
    print(f"{'='*50}")
    print(f"\n✅ Salvo em '{out}'")

    df = pd.read_csv(out, nrows=5)
    print("\nAmostra:")
    print(df["sentence"].to_string(index=False))

    return df


def _save_chunk(sentences: list, out: Path, first: bool):
    df = pd.DataFrame({
        "sentence": sentences,
        "age":      None,
        "underage": False,
        "source":   "blogset_br",
        "language": "pt-BR",
    })
    df = df.drop_duplicates(subset=["sentence"])
    df.to_csv(out, mode="w" if first else "a", header=first, index=False)


if __name__ == "__main__":
    collect_blogset_br()