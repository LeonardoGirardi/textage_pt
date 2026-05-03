"""
src/collection/collect_essay_br.py

Coleta redações do Essay-BR segmentadas em sentenças individuais.
Fonte: https://github.com/lplnufpi/essay-br (versão estendida)
Faixa etária: 14–17 anos → idade central: 15
"""

import ast
import re
import subprocess
from pathlib import Path
import pandas as pd

IDADE_ENSINO_MEDIO = 15
REPO_URL  = "https://github.com/lplnufpi/essay-br.git"
CLONE_DIR = Path("data/raw/essay_br_repo")

# limites por sentença após segmentação
MIN_WORDS = 5
MAX_WORDS = 80


def segment_into_sentences(text: str) -> list[str]:
    """
    Segmenta texto em sentenças usando pontuação.
    Retorna lista de sentenças limpas.
    """
    # divide por . ! ? seguidos de espaço ou fim de string
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    result = []
    for s in sentences:
        s = s.strip()
        words = s.split()
        if MIN_WORDS <= len(words) <= MAX_WORDS:
            result.append(s)
    return result


def flatten_essay(text: str) -> str:
    """Converte lista de parágrafos em texto corrido."""
    text = str(text).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return " ".join(str(p).strip() for p in parsed)
    except Exception:
        pass
    text = text.strip("[]").replace("', '", " ").replace('", "', " ").strip("'\"")
    return text


def collect_essay_br(output_path: str = "data/processed/essay_br.csv") -> pd.DataFrame:
    # 1. Clona o repositório se ainda não existe
    if not CLONE_DIR.exists():
        print("⬇️  Clonando repositório Essay-BR...")
        result = subprocess.run(
            ["git", "clone", "--depth=1", REPO_URL, str(CLONE_DIR)],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"⚠️  Erro ao clonar: {result.stderr}")
            return pd.DataFrame()
        print("✓ Repositório clonado")
    else:
        print(f"✓ Repositório já existe em '{CLONE_DIR}'")

    # 2. Carrega os arquivos de dados
    data_files = [
        f for f in CLONE_DIR.rglob("*.csv")
        if ".git" not in str(f) and "prompts" not in f.name
    ]

    dfs = []
    for f in data_files:
        try:
            df = pd.read_csv(f, encoding="utf-8", on_bad_lines="skip")
            print(f"  ✓ {f.name}: {len(df):,} redações | colunas: {list(df.columns)}")
            dfs.append(df)
        except Exception as e:
            print(f"  ✗ {f.name}: {e}")

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)

    # 3. Identifica coluna de texto
    text_col = _find_column(df, ["essay", "text", "texto", "redacao", "redação", "content"])
    if text_col is None:
        print(f"⚠️  Coluna de texto não encontrada. Colunas: {list(df.columns)}")
        return pd.DataFrame()

    print(f"\n  Coluna de texto: '{text_col}'")
    print("  Convertendo e segmentando em sentenças...")

    # 4. Flatten + segmentação
    records = []
    for raw_text in df[text_col]:
        full_text = flatten_essay(raw_text)
        sentences = segment_into_sentences(full_text)
        for sent in sentences:
            records.append({
                "sentence": sent,
                "age":      IDADE_ENSINO_MEDIO,
                "underage": True,
                "source":   "essay_br",
                "language": "pt-BR",
            })

    df_final = pd.DataFrame(records)
    df_final = df_final.drop_duplicates(subset=["sentence"]).reset_index(drop=True)

    # estatísticas de comprimento
    n_words = df_final["sentence"].str.split().str.len()

    print(f"\n{'='*50}")
    print(f"Redações originais : {len(df):,}")
    print(f"Sentenças geradas  : {len(df_final):,}")
    print(f"Média por redação  : {len(df_final)/len(df):.1f} sentenças")
    print(f"Palavras/sentença  : {n_words.mean():.1f} média | {n_words.min()}–{n_words.max()} range")
    print(f"Idade atribuída    : {IDADE_ENSINO_MEDIO} anos (média ensino médio)")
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
    collect_essay_br()