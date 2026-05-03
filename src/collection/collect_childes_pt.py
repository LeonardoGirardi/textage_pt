"""
src/collection/collect_childes_pt.py

Coleta transcrições de fala infantil em português do banco CHILDES.
Lê arquivos .cha locais extraídos de qualquer corpus CHILDES em PT.

Referência: https://childes.talkbank.org/access/Romance/Portuguese/
"""

import re
from pathlib import Path

import pandas as pd


def parse_cha_file(filepath: Path) -> list[dict]:
    """
    Extrai linhas do falante CHI (criança) de um arquivo .cha do CHILDES.

    Parâmetros
    ----------
    filepath : caminho para o arquivo .cha

    Retorna
    -------
    Lista de dicionários com 'sentence' e 'age_months'
    """
    records = []
    current_age_months = None

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for line in lines:
        # extrai idade do cabeçalho: @ID: pt|corpus|CHI|2;6.11|...
        # formato: ANOS;MESES.DIAS
        age_match = re.search(r"CHI\|(\d+);(\d*)", line)
        if age_match:
            years = int(age_match.group(1))
            months_part = age_match.group(2)
            extra_months = int(months_part) if months_part else 0
            # corrige erros de digitação como "20;06" que deveria ser "2;06"
            # CHILDES PT cobre crianças até ~12 anos
            if years > 12:
                years = years // 10
            current_age_months = years * 12 + extra_months

        # linhas do falante CHI
        if line.startswith("*CHI:"):
            utterance = line[5:].strip()

            # remove timestamps numéricos: 39252_39752
            utterance = re.sub(r"\d+_\d+", "", utterance)
            # remove blocos entre colchetes: [: xxx], [x], [/], etc.
            utterance = re.sub(r"\[.*?\]", "", utterance)
            # remove códigos @: @wp, @i, @o, @si, etc.
            utterance = re.sub(r"\w+@\w+", "", utterance)
            # remove palavras ininteligíveis: xxx, yyy, www
            utterance = re.sub(r"\b(xxx|yyy|www)\b", "", utterance)
            # remove marcadores de pausa e fragmentos: (.), (..)
            utterance = re.sub(r"\(\.\.*\)", "", utterance)
            # remove fragmentos fonéticos entre parênteses: (f), (m)
            utterance = re.sub(r"\([a-zA-Z]+\)", "", utterance)
            # remove &xxx (falsos começos)
            utterance = re.sub(r"&\S+", "", utterance)
            # remove +xxx (continuações)
            utterance = re.sub(r"\+\S+", "", utterance)
            # remove chevrons < >
            utterance = re.sub(r"[<>]", "", utterance)
            # remove pontuação de terminal CHAT (. ! ?)
            utterance = re.sub(r"[.!?]+$", "", utterance)
            # normaliza espaços
            utterance = re.sub(r"\s+", " ", utterance).strip()

            if len(utterance.split()) >= 2:
                records.append({
                    "sentence": utterance,
                    "age_months": current_age_months,
                    "age": (current_age_months // 12) if current_age_months else None,
                    "source": f"childes_{filepath.stem}",
                })

    return records


def collect_childes(raw_dir: str = "data/raw/childes_pt") -> pd.DataFrame:
    """
    Percorre todos os arquivos .cha no diretório e consolida em DataFrame.
    Funciona com qualquer estrutura de subpastas — busca recursiva.
    """
    raw_path = Path(raw_dir)
    cha_files = list(raw_path.rglob("*.cha"))

    if not cha_files:
        print(f"⚠️  Nenhum arquivo .cha encontrado em '{raw_dir}'")
        print("    Verifique se os arquivos foram extraídos corretamente.")
        return pd.DataFrame(columns=["sentence", "age_months", "age", "source"])

    print(f"📂 {len(cha_files)} arquivos .cha encontrados em '{raw_dir}'")

    all_records = []
    sem_idade = 0

    for cha_file in sorted(cha_files):
        records = parse_cha_file(cha_file)
        sem_idade += sum(1 for r in records if r["age"] is None)
        all_records.extend(records)
        print(f"  ✓ {cha_file.name}: {len(records)} utterances")

    if not all_records:
        print("⚠️  Nenhuma utterance CHI extraída. Verifique o formato dos arquivos.")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df["underage"] = True
    df["language"] = "pt-BR"

    print(f"\n{'='*50}")
    print(f"Total de sentenças : {len(df):,}")
    print(f"Sem idade extraída : {sem_idade:,}")
    print(f"Idades distintas   : {df['age'].dropna().nunique()}")
    if df["age"].notna().any():
        print(f"Faixa etária       : {int(df['age'].min())}–{int(df['age'].max())} anos")
    print(f"{'='*50}")

    return df


if __name__ == "__main__":
    df = collect_childes()

    if not df.empty:
        out = Path("data/processed/childes_pt.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\n✅ Salvo em '{out}'")
        print("\nAmostra:")
        print(df[["sentence", "age", "underage"]].head(10).to_string(index=False))