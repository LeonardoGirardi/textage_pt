"""
src/features/evaluate_features.py

Avalia os atributos linguísticos extraídos por src/features/extract_features.py
ANTES de decidir quais entram no modelo — pedido do orientador ("encontrar o
máximo de atributos possíveis, e avaliar o que nos serve e o que não").

Duas análises:

  1. Matriz de correlação FEATURE x FEATURE (redundância), sobre o dataset
     inteiro: atributos muito correlacionados entre si (ex.: os índices de
     Flesch são combinação linear de avg_sentence_length e
     avg_syllables_per_word) carregam pouca informação nova — não há razão
     para manter os dois num modelo.
  2. Correlação direta com a CLASSE (underage), sobre o dataset inteiro:
     "isso ajuda a separar menor de maior NESTE dataset?" (relevante pra
     performance do baseline, mesmo quando o atributo capturar gênero
     textual em vez de idade). Ver docstring de correlacao_com_classe()
     para a leitura correta desse número.

Pré-requisito: rodar antes src/exploration/build_and_explore.py, que gera
data/final/textage_pt_prepared.parquet (dataset limpo + group_id + todos os
atributos de src/features/extract_features.py).

Saídas em outputs/results/dataset/ (diagnóstico do dataset, não depende de
qual classificador é treinado em cima):
  - matriz_correlacao_atributos.csv
  - atributos_redundantes.csv (só os pares acima do limiar)
  - correlacao_classe_underage.csv
Gráficos: scripts/exploratorio/gerar_graficos.py lê esses CSVs e desenha em
outputs/plots/dataset/.

Leitura dos resultados: correlação aqui é EVIDÊNCIA, não decisão automática.
Um atributo com |r| baixo não necessariamente é inútil (pode ter relação
não-linear, ou só discriminar em conjunto com outros — é por isso que o
teste real de utilidade vem depois, na performance do modelo).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.extract_features import FEATURE_COLUMNS  # noqa: E402


# Limiar para reportar um par de atributos como redundante
_REDUNDANCY_THRESHOLD = 0.8

# Tamanho mínimo de amostra (após remover NaN) pra considerar a correlação confiável
_MIN_N = 30


def _prep_numeric(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Converte bool->float, coage o resto pra numérico, preserva NaN (não inventa 0)."""
    out = pd.DataFrame(index=df.index)
    for c in cols:
        if c not in df.columns:
            continue
        s = df[c]
        s = s.astype(float) if s.dtype == bool else pd.to_numeric(s, errors="coerce")
        out[c] = s
    return out


def matriz_redundancia(
    df: pd.DataFrame,
    results_dir: str = "outputs/results/dataset",
    threshold: float = _REDUNDANCY_THRESHOLD,
) -> pd.DataFrame:
    """
    Matriz de correlação (Pearson) entre TODOS os atributos, sobre o
    dataset inteiro (todas as fontes) — aqui o objetivo não é medir efeito
    de idade, é detectar redundância entre atributos.
    """
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    feats = _prep_numeric(df, FEATURE_COLUMNS)
    feats = feats.loc[:, feats.nunique(dropna=True) > 1]  # remove colunas constantes/vazias (ex.: sem léxico instalado)
    corr = feats.corr(method="pearson")

    out_csv = Path(results_dir) / "matriz_correlacao_atributos.csv"
    corr.to_csv(out_csv)
    print(f"\n🔗 Matriz de correlação entre atributos salva em {out_csv}")

    cols = corr.columns.tolist()
    pares = [
        {"atributo_1": cols[i], "atributo_2": cols[j], "pearson_r": corr.iloc[i, j]}
        for i in range(len(cols))
        for j in range(i + 1, len(cols))
        if pd.notna(corr.iloc[i, j]) and abs(corr.iloc[i, j]) >= threshold
    ]
    pares_df = pd.DataFrame(pares)
    if not pares_df.empty:
        pares_df = pares_df.sort_values(by="pearson_r", key=lambda s: s.abs(), ascending=False)

    print(f"\n⚠️  Pares de atributos redundantes (|r| >= {threshold}): {len(pares_df)}")
    if not pares_df.empty:
        print(pares_df.to_string(index=False))
        pares_csv = Path(results_dir) / "atributos_redundantes.csv"
        pares_df.to_csv(pares_csv, index=False)
        print(f"  💾 {pares_csv}")
    else:
        print("  Nenhum par acima do limiar — sem redundância óbvia detectada.")


    return corr


def correlacao_com_classe(
    df: pd.DataFrame,
    results_dir: str = "outputs/results/dataset",
) -> pd.DataFrame:
    """
    Correlaciona cada atributo diretamente com a classe binária (underage),
    sobre o dataset INTEIRO (todas as fontes) — point-biserial correlation
    (= Pearson entre uma variável contínua e uma binária 0/1: menor=1,
    maior=0). É a versão numérica da tabela de médias por classe já vista
    em feature_eda() (build_and_explore.py), só que expressa como
    correlação.

    IMPORTANTE — isso responde "o atributo ajuda a separar menor de maior
    NESTE dataset?" (relevante pra performance do classificador), não "o
    atributo reflete idade de fato?" (relevante pra validade do achado).
    Como underage é quase colineado com source (a maioria das fontes é de
    uma classe só), um atributo pode ter |r| alto aqui só por capturar
    gênero textual: é o confundimento classe/fonte já documentado, só que
    quantificado.
    """
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    feats = _prep_numeric(df, FEATURE_COLUMNS)
    target = df["underage"].astype(float)  # menor=1, maior=0

    rows = []
    for col in feats.columns:
        pair = pd.concat([feats[col], target], axis=1).dropna()
        pair.columns = [col, "underage"]
        if len(pair) < _MIN_N or pair[col].nunique() < 2:
            continue
        rows.append({
            "atributo": col,
            "n": len(pair),
            "pearson_r": pair[col].corr(pair["underage"], method="pearson"),
            "spearman_r": pair[col].corr(pair["underage"], method="spearman"),
        })

    result_df = pd.DataFrame(rows).sort_values(
        by="pearson_r", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    out_csv = Path(results_dir) / "correlacao_classe_underage.csv"
    result_df.to_csv(out_csv, index=False)
    print(f"\n📈 Correlação direta com a classe (menor=1/maior=0) — dataset inteiro, {len(result_df)} atributos")
    print(result_df.head(15).to_string(index=False))
    print(f"  💾 {out_csv}")


    return result_df


if __name__ == "__main__":
    _t0 = time.perf_counter()

    prepared_path = Path("data/final/textage_pt_prepared.parquet")
    if not prepared_path.exists():
        raise FileNotFoundError(
            f"'{prepared_path}' não encontrado. Rode primeiro: "
            f"python src/exploration/build_and_explore.py"
        )

    print(f"📂 Carregando '{prepared_path}'...")
    df = pd.read_parquet(prepared_path)
    print(f"  {len(df):,} linhas")

    matriz_redundancia(df)
    correlacao_com_classe(df)

    print(f"\n⏱️  Tempo total de execução: {time.perf_counter() - _t0:.1f}s")
