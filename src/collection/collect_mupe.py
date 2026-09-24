"""
src/collection/collect_mupe.py

Coleta a fala dos ENTREVISTADOS do MuPe Life Stories Dataset (Leal et al.,
COLING 2025): 289 entrevistas de história de vida do Museu da Pessoa
(gravadas em 2007–2010), transcritas e segmentadas pelo NILC/USP.
Fonte: https://huggingface.co/datasets/nilc-nlp/CORAA-MUPE-ASR

Idade: exata por entrevistado, calculada pelo próprio dataset como
(ano da gravação − ano de nascimento), preenchida só para
speaker_type = "R" (entrevistado). A fala dos entrevistadores (P/1, P/2,
P/3) é descartada, porque não tem idade. underage = age < 18, igual à regra
geral do projeto.

Composição (verificada em 23/09/2026): 289 entrevistados, dos quais só 2
são menores de idade (16 e 17 anos, ~1,8 h de fala); o restante é adulto,
com predominância de pessoas com 40 anos ou mais. Na prática, a fonte serve
como fala adulta espontânea com idade exata, mais os 2 adolescentes como
contra-exemplos no mesmo gênero (entrevista), no mesmo papel dos menores
reais do B2W-Reviews.

group_id: código do entrevistado (speaker_code), para que todas as falas
de uma pessoa fiquem na mesma partição do split.

ENGATILHADO, NÃO ATIVADO: gera data/processed/mupe.csv, mas a fonte não
está em configs/config.yaml nem em build_and_explore.py. O dataset atual
não muda até isso ser decidido.

Licença: o cartão do dataset no Hugging Face não declara licença;
confirmar com o NILC antes de publicar qualquer dataset derivado.

Uso:
    python src/collection/collect_mupe.py

Lê: data/raw/mupe/data/*.parquet (snapshot do repositório no Hugging Face;
    só as colunas de texto e metadados são lidas, o áudio é ignorado)
Gera: data/raw/mupe_texto.parquet (texto + metadados de todos os segmentos,
      incluindo entrevistadores — cópia leve para não depender do áudio)
      data/processed/mupe.csv (schema da Tabela 1 + group_id, só entrevistados)
"""

import glob
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

RAW_DIR = Path("data/raw/mupe/data")
EXTRATO = Path("data/raw/mupe_texto.parquet")
COLUNAS = ["audio_name", "speaker_type", "speaker_code", "speaker_gender", "age", "recording_year",
           "education", "birth_state", "duration", "normalized_text", "original_text"]
MIN_WORDS = 3  # mesmo mínimo do resto do projeto (o filtro fino de 3–100 tokens é na limpeza)


def extrair_texto() -> pd.DataFrame:
    """Lê só texto e metadados dos parquets (sem o áudio) e salva uma cópia leve."""
    if EXTRATO.exists():
        return pd.read_parquet(EXTRATO)
    arquivos = sorted(glob.glob(str(RAW_DIR / "*.parquet")))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum parquet em '{RAW_DIR}'. Baixe o dataset nilc-nlp/CORAA-MUPE-ASR.")
    partes = []
    for f in arquivos:
        df = pq.read_table(f, columns=COLUNAS).to_pandas()
        df["particao_mupe"] = Path(f).name.split("-")[0]
        partes.append(df)
    extrato = pd.concat(partes, ignore_index=True)
    extrato.to_parquet(EXTRATO, index=False)
    print(f"💾 {EXTRATO}: {len(extrato):,} segmentos (texto + metadados)")
    return extrato


def collect_mupe(output_path: str = "data/processed/mupe.csv") -> pd.DataFrame:
    seg = extrair_texto()
    r = seg[(seg["speaker_type"] == "R") & (seg["age"] > 0)].copy()
    # original_text preserva maiúsculas e pontuação (como as outras fontes); cai para o normalizado se vazio
    texto = r["original_text"].fillna("").astype(str).str.strip()
    texto = texto.where(texto != "", r["normalized_text"].astype(str).str.strip())
    df = pd.DataFrame({
        "text": texto.values,
        "underage": (r["age"] < 18).values,
        "age": r["age"].astype(int).values,
        "source": "mupe",
        "language": "pt-BR",
        "group_id": ("mupe::" + r["speaker_code"].astype(str)).values,
    })
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pessoas = df.groupby("group_id")["age"].first()
    print(f"💾 {out}: {len(df):,} segmentos de {len(pessoas)} entrevistados")
    print(f"   menores de 18: {int((pessoas < 18).sum())} pessoas, {int(df['underage'].sum()):,} segmentos "
          f"(idades {sorted(pessoas[pessoas < 18].tolist())})")
    print(f"   maiores: {int((pessoas >= 18).sum())} pessoas, {int((~df['underage']).sum()):,} segmentos")
    return df


if __name__ == "__main__":
    collect_mupe()
