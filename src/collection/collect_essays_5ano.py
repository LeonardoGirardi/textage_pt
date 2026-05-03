"""
src/collection/collect_essays_5ano.py

Coleta redações de alunos do 5º ano segmentadas em sentenças.
Faixa etária: ~10 anos

Fonte: https://www.kaggle.com/datasets/moesiof/portuguese-narrative-essays
Download: kagglehub.dataset_download("moesiof/portuguese-narrative-essays")
"""

import re
from pathlib import Path
import pandas as pd

IDADE_5ANO = 10
MIN_WORDS  = 5
MAX_WORDS  = 80

KAGGLE_CACHE = Path.home() / ".cache/kagglehub/datasets/moesiof/portuguese-narrative-essays"


def clean_essay_text(text: str) -> str:
    """Remove marcadores do corpus e normaliza o texto."""
    text = str(text)
    # remove marcadores [T], [X], [F], etc.
    text = re.sub(r'\[[A-Z]\]', '', text)
    # remove marcadores de linha — no início
    text = re.sub(r'^\s*—\s*', '', text, flags=re.MULTILINE)
    # remove hífens isolados
    text = re.sub(r'\s—\s', ' ', text)
    # une linhas quebradas em texto corrido
    text = re.sub(r'\n+', ' ', text)
    # normaliza espaços
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def segment_into_sentences(text: str) -> list[str]:
    """Segmenta texto em sentenças por pontuação."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    result = []
    for s in sentences:
        s = s.strip()
        words = s.split()
        if MIN_WORDS <= len(words) <= MAX_WORDS:
            result.append(s)
    return result


def find_data_files() -> list[Path]:
    if KAGGLE_CACHE.exists():
        files = list(KAGGLE_CACHE.rglob("*.csv")) + list(KAGGLE_CACHE.rglob("*.json"))
        if files:
            return files
    local = Path("data/raw/essays_5ano")
    if local.exists():
        return list(local.rglob("*.csv")) + list(local.rglob("*.json"))
    return []


def collect_essays_5ano(output_path: str = "data/processed/essays_5ano.csv") -> pd.DataFrame:
    files = find_data_files()

    if not files:
        print("⚠️  Nenhum arquivo encontrado.")
        print("    Execute: python -c \"import kagglehub; kagglehub.dataset_download('moesiof/portuguese-narrative-essays')\"")
        return pd.DataFrame()

    print(f"📂 {len(files)} arquivo(s) encontrado(s)")
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, encoding="utf-8", on_bad_lines="skip") if f.suffix == ".csv" else pd.read_json(f)
            print(f"  ✓ {f.name}: {len(df):,} linhas | colunas: {list(df.columns)}")
            dfs.append(df)
        except Exception:
            try:
                df = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip")
                dfs.append(df)
            except Exception as e:
                print(f"  ✗ {f.name}: {e}")

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)

    text_col = _find_column(df, ["essay", "text", "texto", "redacao", "redação",
                                  "narrative", "content", "writing", "story"])
    if text_col is None:
        print(f"⚠️  Coluna de texto não encontrada. Colunas: {list(df.columns)}")
        return pd.DataFrame()

    print(f"\n  Coluna de texto: '{text_col}'")
    print("  Limpando marcadores e segmentando em sentenças...")

    records = []
    for raw_text in df[text_col]:
        clean = clean_essay_text(raw_text)
        sentences = segment_into_sentences(clean)
        for sent in sentences:
            records.append({
                "sentence": sent,
                "age":      IDADE_5ANO,
                "underage": True,
                "source":   "essays_5ano",
                "language": "pt-BR",
            })

    df_final = pd.DataFrame(records)
    df_final = df_final.drop_duplicates(subset=["sentence"]).reset_index(drop=True)

    n_words = df_final["sentence"].str.split().str.len()

    print(f"\n{'='*50}")
    print(f"Redações originais : {len(df):,}")
    print(f"Sentenças geradas  : {len(df_final):,}")
    print(f"Média por redação  : {len(df_final)/len(df):.1f} sentenças")
    print(f"Palavras/sentença  : {n_words.mean():.1f} média | {n_words.min()}–{n_words.max()} range")
    print(f"Idade atribuída    : {IDADE_5ANO} anos (5º ano EF)")
    print(f"Label              : underage=True")
    print(f"{'='*50}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(out, index=False)
    print(f"\n✅ Salvo em '{out}'")
    print("\nAmostra:")
    print(df_final["sentence"].head(5).to_string(index=False))

    return df_final


def _find_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if any(k in col.lower() for k in candidates):
            return col
    return None


if __name__ == "__main__":
    collect_essays_5ano()