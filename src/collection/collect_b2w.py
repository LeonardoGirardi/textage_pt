"""
src/collection/collect_b2w.py

Coleta reviews do B2W-Reviews01 (Americanas.com) com idade calculada.
Fonte: https://github.com/americanas-tech/b2w-reviews01

O B2W-Reviews01 foi coletado entre janeiro e maio de 2018; a idade do
reviewer é, portanto, calculada como (2018 - ano_de_nascimento),
conforme metodologia (seção 6.4).

Schema de saída (Tabela 1): text, underage, age, source, language.
"""

from pathlib import Path
import pandas as pd

# Ano de coleta do dataset (B2W-Reviews01: jan-mai 2018)
ANO_COLETA = 2018

B2W_URL = "https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/main/B2W-Reviews01.csv"


def collect_b2w(output_path: str = "data/processed/b2w_adults.csv") -> pd.DataFrame:
    """
    Baixa e processa o B2W-Reviews01.
    Gera o CSV intermediário no schema da Tabela 1 do TCC.
    """
    print("⬇️  Baixando B2W-Reviews01 do GitHub...")
    try:
        df = pd.read_csv(B2W_URL, sep=",", encoding="utf-8", on_bad_lines="skip")
    except Exception as e:
        print(f"⚠️  Erro ao baixar: {e}")
        local = Path("data/raw/b2w/B2W-Reviews01.csv")
        if local.exists():
            print(f"    Carregando arquivo local: {local}")
            df = pd.read_csv(local, sep=",", encoding="utf-8", on_bad_lines="skip")
        else:
            return pd.DataFrame()

    print(f"✓ {len(df):,} reviews carregadas")

    birth_col = _find_column(df, ["reviewer_birth_year", "birth_year", "ano_nascimento", "birth", "born"])
    text_col = _find_column(df, ["review_text", "text", "texto", "body", "review_title", "title", "comment"])

    if birth_col is None or text_col is None:
        print(f"⚠️  Colunas obrigatórias não encontradas. Colunas: {list(df.columns)}")
        return pd.DataFrame()

    print(f"  Coluna de nascimento : '{birth_col}'")
    print(f"  Coluna de texto      : '{text_col}'")

    # Idade = ano_coleta - ano_nascimento (seção 6.4)
    df["age"] = ANO_COLETA - pd.to_numeric(df[birth_col], errors="coerce")

    # Validação de idade (seção 6.3): descarta ausente, negativa e > 110
    df = df[df["age"].notna()]
    df = df[(df["age"] >= 18) & (df["age"] <= 110)].copy()
    print(f"  Após validação de idade (18-110 anos): {len(df):,} reviews")

    # group_id identifica cada review individualmente: como não há
    # segmentação (uma linha = um documento), cada review é seu próprio
    # grupo, mas a coluna é mantida para uniformidade do pipeline de split.
    group_ids = [f"b2w::{i}" for i in df.index]

    # Schema da Tabela 1 + group_id (metadado interno para o split)
    df_final = pd.DataFrame({
        "text":     df[text_col].astype(str).str.strip(),
        "underage": False,
        "age":      df["age"].astype(int),
        "source":   "b2w_reviews",
        "language": "pt-BR",
        "group_id": group_ids,
    })

    # Filtro de comprimento conforme seção 6.3: mínimo 3 tokens
    df_final = df_final[df_final["text"].str.split().str.len() >= 3]

    # Remoção de duplicatas conforme seção 6.3
    df_final = df_final.drop_duplicates(subset=["text"]).reset_index(drop=True)

    print(f"\n{'='*50}")
    print(f"Total de entradas : {len(df_final):,}")
    print(f"Faixa etária      : {df_final['age'].min()}-{df_final['age'].max()} anos")
    print(f"Média de idade    : {df_final['age'].mean():.1f} anos")
    print(f"{'='*50}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(out, index=False)
    print(f"\n✅ Salvo em '{out}'")

    print("\nAmostra:")
    print(df_final[["text", "underage", "age"]].head(5).to_string(index=False))

    return df_final


def _find_column(df: pd.DataFrame, candidates: list) -> str | None:
    """Busca coluna por lista de candidatos ou palavra-chave."""
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if any(k in col.lower() for k in candidates):
            return col
    return None


if __name__ == "__main__":
    import time
    _t0 = time.perf_counter()
    collect_b2w()
    print(f"\n⏱️  Tempo total de execução: {time.perf_counter() - _t0:.1f}s")