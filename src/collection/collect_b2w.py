"""
src/collection/collect_b2w.py

Coleta reviews do B2W-Reviews01 (Americanas.com) com idade calculada.
Fonte: https://github.com/americanas-tech/b2w-reviews01

O dataset contém ano de nascimento do reviewer — calculamos a idade
na época da coleta (Janeiro–Maio 2018).
"""

from pathlib import Path
import pandas as pd

# Ano de coleta do dataset (Janeiro–Maio 2018)
ANO_COLETA = 2018

# URL do CSV no GitHub oficial
B2W_URL = "https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/main/B2W-Reviews01.csv"


def collect_b2w(output_path: str = "data/processed/b2w_adults.csv") -> pd.DataFrame:
    """
    Baixa e processa o B2W-Reviews01 direto do GitHub.
    Calcula a idade do reviewer na época do comentário.
    """
    print("⬇️  Baixando B2W-Reviews01 do GitHub...")
    try:
        df = pd.read_csv(B2W_URL, sep=",", encoding="utf-8", on_bad_lines="skip")
    except Exception as e:
        print(f"⚠️  Erro ao baixar: {e}")
        print("    Tente baixar manualmente em:")
        print("    https://github.com/americanas-tech/b2w-reviews01")
        print("    e coloque o CSV em data/raw/b2w/B2W-Reviews01.csv")
        local = Path("data/raw/b2w/B2W-Reviews01.csv")
        if local.exists():
            print(f"    Carregando arquivo local: {local}")
            df = pd.read_csv(local, sep=",", encoding="utf-8", on_bad_lines="skip")
        else:
            return pd.DataFrame()

    print(f"✓ {len(df):,} reviews carregadas")
    print(f"  Colunas disponíveis: {list(df.columns)}")

    # identifica coluna de ano de nascimento
    birth_col = _find_column(df, ["reviewer_birth_year", "birth_year", "ano_nascimento", "birth", "born"])
    if birth_col is None:
        print("⚠️  Coluna de ano de nascimento não encontrada.")
        return pd.DataFrame()
    print(f"  Coluna de nascimento : '{birth_col}'")

    # identifica coluna de texto
    text_col = _find_column(df, ["review_text", "text", "texto", "body", "review_title", "title", "comment"])
    if text_col is None:
        print("⚠️  Coluna de texto não encontrada.")
        return pd.DataFrame()
    print(f"  Coluna de texto      : '{text_col}'")

    # calcula idade na época da coleta
    df["age"] = ANO_COLETA - pd.to_numeric(df[birth_col], errors="coerce")

    print(f"\n  Distribuição de idades (antes do filtro):")
    print(f"    Mínima : {df['age'].min():.0f}")
    print(f"    Máxima : {df['age'].max():.0f}")
    print(f"    Média  : {df['age'].mean():.1f}")

    # filtra idades válidas (18–100 anos)
    df = df[(df["age"] >= 18) & (df["age"] <= 100)].copy()
    print(f"\n  Após filtro (18–100 anos): {len(df):,} reviews")

    # monta dataset final
    df_final = pd.DataFrame({
        "sentence": df[text_col].astype(str).str.strip(),
        "age":      df["age"].astype(int),
        "underage": False,
        "source":   "b2w_reviews",
        "language": "pt-BR",
    })

    # remove reviews muito curtas ou vazias
    df_final = df_final[df_final["sentence"].str.split().str.len() >= 5]
    df_final = df_final.drop_duplicates(subset=["sentence"]).reset_index(drop=True)

    print(f"\n{'='*50}")
    print(f"Total de sentenças : {len(df_final):,}")
    print(f"Faixa etária       : {df_final['age'].min()}–{df_final['age'].max()} anos")
    print(f"Média de idade     : {df_final['age'].mean():.1f} anos")
    print(f"{'='*50}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(out, index=False)
    print(f"\n✅ Salvo em '{out}'")

    print("\nAmostra:")
    print(df_final[["sentence", "age", "underage"]].head(5).to_string(index=False))

    return df_final


def _find_column(df: pd.DataFrame, candidates: list) -> str | None:
    """Busca coluna por lista de candidatos ou palavra-chave."""
    for col in candidates:
        if col in df.columns:
            return col
    # busca parcial
    for col in df.columns:
        if any(k in col.lower() for k in candidates):
            return col
    return None


if __name__ == "__main__":
    collect_b2w()