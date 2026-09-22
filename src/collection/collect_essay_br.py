"""
src/collection/collect_essay_br.py

Coleta redações do Essay-BR (corpus de redações de alunos brasileiros).
Fonte: https://github.com/lplnufpi/essay-br

Conforme metodologia (seção 6.4), não há idade explícita disponível para
fontes escolares; todas as entradas recebem underage = True por natureza
da fonte e age = NaN (seção 6.5 reconhece essa ausência como esperada).

Schema de saída (Tabela 1): text, underage, age, source, language.
"""

import ast
import re
import subprocess
from pathlib import Path
import pandas as pd

REPO_URL  = "https://github.com/lplnufpi/essay-br.git"
CLONE_DIR = Path("data/raw/essay_br_repo")

# Limites por sentença após segmentação (mínimo conforme seção 6.3)
MIN_WORDS = 3
MAX_WORDS = 80

# Corte de balanceamento (22/09/2026, pedido do orientador): Essay-BR
# sozinho era 61,4% da classe Menor (69.034 de 112.351) mesmo depois da
# entrada do C-ORAL-BRASIL/Discurso&Gramática do lado Adulto — o mesmo
# problema de fonte dominante dentro da classe, só que no Menor. Reduzido
# por amostragem aleatória (seed fixa, reprodutível) para ficar perto do
# alvo combinado de ~60k para a classe Menor (Essay-BR 30k + CHILDES-PT
# 20k + as fontes pequenas de idade real: Redações, DG, B2W e C-ORAL
# minoritários ≈ 9,8k). Ver corte equivalente em collect_childes_pt.py e
# collect_b2w.py (MAX_OF_AGE_ROWS, do lado Adulto).
MAX_ROWS = 30_000
RANDOM_SEED = 42


def segment_into_sentences(text: str) -> list[str]:
    """Segmenta texto em sentenças por pontuação terminal."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    result = []
    for s in sentences:
        s = s.strip()
        words = s.split()
        if MIN_WORDS <= len(words) <= MAX_WORDS:
            result.append(s)
    return result


def flatten_essay(text: str) -> str:
    """Converte lista de parágrafos (formato original) em texto corrido."""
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
    """Clona o repositório (se necessário) e gera o CSV intermediário."""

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

    data_files = [
        f for f in CLONE_DIR.rglob("*.csv")
        if ".git" not in str(f) and "prompts" not in f.name
    ]

    dfs = []
    for f in data_files:
        try:
            df = pd.read_csv(f, encoding="utf-8", on_bad_lines="skip")
            print(f"  ✓ {f.name}: {len(df):,} redações")
            dfs.append(df)
        except Exception as e:
            print(f"  ✗ {f.name}: {e}")

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)

    text_col = _find_column(df, ["essay", "text", "texto", "redacao", "redação", "content"])
    if text_col is None:
        print(f"⚠️  Coluna de texto não encontrada. Colunas: {list(df.columns)}")
        return pd.DataFrame()

    print(f"\n  Coluna de texto: '{text_col}'")
    print("  Segmentando em sentenças...")

    records = []
    for essay_idx, raw_text in enumerate(df[text_col]):
        full_text = flatten_essay(raw_text)
        # group_id identifica a redação de origem: usado no split
        # treino/val/teste para manter todas as sentenças de uma mesma
        # redação no mesmo conjunto (evita vazamento de dados).
        group_id = f"essay_br::{essay_idx}"
        for sent in segment_into_sentences(full_text):
            records.append({
                "text":     sent,
                "underage": True,
                "age":      pd.NA,   # Seção 6.4: idade ausente em fontes escolares
                "source":   "essay_br",
                "language": "pt-BR",
                "group_id": group_id,
            })

    # Schema da Tabela 1 + group_id (metadado interno para o split)
    df_final = pd.DataFrame(records, columns=["text", "underage", "age", "source", "language", "group_id"])

    # Remoção de duplicatas conforme seção 6.3
    df_final = df_final.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Corte de balanceamento (ver nota no topo do módulo): reduz por
    # amostragem aleatória até MAX_ROWS.
    n_antes = len(df_final)
    if n_antes > MAX_ROWS:
        df_final = df_final.sample(n=MAX_ROWS, random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"\n✂️  Corte de balanceamento: {n_antes:,} → {MAX_ROWS:,} "
              f"(amostragem aleatória, seed={RANDOM_SEED})")

    n_words = df_final["text"].str.split().str.len()

    print(f"\n{'='*50}")
    print(f"Redações originais : {len(df):,}")
    print(f"Sentenças geradas  : {len(df_final):,}")
    if len(df) > 0:
        print(f"Média por redação  : {len(df_final)/len(df):.1f} sentenças")
    print(f"Palavras/sentença  : {n_words.mean():.1f} média | {n_words.min()}-{n_words.max()} range")
    print(f"Label              : underage=True; age=NaN")
    print(f"{'='*50}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(out, index=False)
    print(f"\n✅ Salvo em '{out}'")

    print("\nAmostra:")
    print(df_final[["text", "underage"]].head(5).to_string(index=False))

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
    import time
    _t0 = time.perf_counter()
    collect_essay_br()
    print(f"\n⏱️  Tempo total de execução: {time.perf_counter() - _t0:.1f}s")