"""
src/features/evaluate_features.py

Avalia os atributos linguísticos extraídos por src/features/extract_features.py
ANTES de decidir quais entram no modelo — pedido do orientador ("encontrar o
máximo de atributos possíveis, e avaliar o que nos serve e o que não").

Três análises:

  1. Correlação com IDADE REAL, calculada SEPARADAMENTE dentro de cada fonte
     que tem idade individualmente variável (CHILDES-PT: 0-9 anos;
     B2W-Reviews: 18-110 anos). Essencial: correlacionar direto com a classe
     (underage) misturando todas as fontes mediria o confundimento
     classe-fonte já documentado (cada fonte é 100% de uma classe), não o
     efeito da idade em si. Calculando DENTRO de uma única fonte — onde a
     fonte é constante — qualquer correlação encontrada não pode vir desse
     confundimento: é evidência mais forte de que o atributo reflete idade
     de fato, não só "de que fonte veio o texto".
     Essay-BR e Redações do 5º ano ficam de fora desta análise: têm um único
     valor de idade por fonte (15 e 10 anos), sem variância para correlacionar.
  2. Matriz de correlação FEATURE x FEATURE (redundância), sobre o dataset
     inteiro: atributos muito correlacionados entre si (ex.: os índices de
     Flesch são combinação linear de avg_sentence_length e
     avg_syllables_per_word) carregam pouca informação nova — não há razão
     para manter os dois num modelo.
  3. Correlação direta com a CLASSE (underage), sobre o dataset inteiro —
     complementa a análise 1 respondendo uma pergunta diferente: não "isso
     reflete idade de fato?", mas "isso ajuda a separar menor de maior
     NESTE dataset?" (relevante pra performance do baseline, mesmo quando
     o atributo capturar gênero textual em vez de idade). Ver docstring de
     correlacao_com_classe() para a leitura correta desse número.

Pré-requisito: rodar antes src/exploration/build_and_explore.py, que gera
data/final/textage_pt_prepared.parquet (dataset limpo + group_id + todos os
atributos de src/features/extract_features.py).

Saídas em outputs/results/dataset/ (diagnóstico do dataset, não depende de
qual classificador é treinado em cima):
  - correlacao_idade_childes_pt.csv
  - correlacao_idade_b2w_reviews.csv
  - matriz_correlacao_atributos.csv
  - atributos_redundantes.csv (só os pares acima do limiar)
  - correlacao_classe_underage.csv
Saídas em outputs/plots/:
  - 08_correlacao_idade_childes_pt.png
  - 09_correlacao_idade_b2w_reviews.png
  - 10_matriz_correlacao_atributos.png
  - 11_correlacao_classe_underage.png

Leitura dos resultados: correlação aqui é EVIDÊNCIA, não decisão automática.
Um atributo com |r| baixo dentro de cada fonte não necessariamente é inútil
(pode ter relação não-linear, ou só discriminar em conjunto com outros —
é por isso que o teste real de utilidade vem depois, na performance do
modelo). Mas um atributo com |r| ~0 nas duas fontes E que só parecia
"discriminar idade" na comparação por classe (feature_eda) é bom candidato
a artefato do confundimento classe-fonte, não sinal de idade real.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.extract_features import FEATURE_COLUMNS  # noqa: E402


# Fontes com idade individualmente variável (ver docstring acima) — as
# outras duas (Essay-BR, Redações do 5º ano) têm uma idade fixa por fonte
# inteira. Chave = rótulo como aparece na coluna "source" do dataset
# preparado (build_dataset() já mapeia o id bruto pro rótulo de exibição
# via SOURCE_LABELS antes de salvar — usar o id bruto aqui não bateria com
# nada e o filtro ficaria sempre vazio). Valor = slug pra nome de arquivo.
_SOURCES_COM_IDADE_VARIAVEL = {"CHILDES-PT": "childes_pt", "B2W-Reviews": "b2w_reviews"}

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


def correlacao_com_idade(
    df: pd.DataFrame,
    plots_dir: str = "outputs/plots",
    results_dir: str = "outputs/results/dataset",
) -> dict:
    """
    Para cada fonte com idade individualmente variável, correlaciona
    (Pearson e Spearman) cada atributo numérico com a idade real dentro
    daquela fonte. Retorna {fonte: DataFrame ordenado por |pearson_r| desc}.
    """
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    resultados = {}
    for i, (label, slug) in enumerate(_SOURCES_COM_IDADE_VARIAVEL.items()):
        subset = df[df["source"] == label].copy()
        subset["age"] = pd.to_numeric(subset["age"], errors="coerce")
        subset = subset[subset["age"].notna()]
        if subset.empty or subset["age"].nunique() < 2:
            print(f"  ⚠️  '{label}': sem variação de idade suficiente — pulando.")
            continue

        feats = _prep_numeric(subset, FEATURE_COLUMNS)
        rows = []
        for col in feats.columns:
            pair = pd.concat([feats[col], subset["age"]], axis=1).dropna()
            pair.columns = [col, "age"]
            if len(pair) < _MIN_N or pair[col].nunique() < 2:
                continue
            rows.append({
                "atributo": col,
                "n": len(pair),
                "pearson_r": pair[col].corr(pair["age"], method="pearson"),
                "spearman_r": pair[col].corr(pair["age"], method="spearman"),
            })

        if not rows:
            print(f"  ⚠️  '{label}': nenhum atributo com dados suficientes (n>={_MIN_N}) — pulando.")
            continue

        result_df = pd.DataFrame(rows).sort_values(
            by="pearson_r", key=lambda s: s.abs(), ascending=False
        ).reset_index(drop=True)

        out_csv = Path(results_dir) / f"correlacao_idade_{slug}.csv"
        result_df.to_csv(out_csv, index=False)
        print(f"\n📈 Correlação com idade real — {label} ({len(result_df)} atributos avaliados)")
        print(result_df.head(15).to_string(index=False))
        print(f"  💾 {out_csv}")

        top = result_df.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ["#d62728" if v < 0 else "#1f77b4" for v in top["pearson_r"]]
        ax.barh(top["atributo"], top["pearson_r"], color=colors)
        ax.set_xlabel("Correlação de Pearson com idade real")
        ax.set_title(f"Correlação atributo x idade — {label}")
        ax.axvline(0, color="black", linewidth=0.8)
        plt.tight_layout()
        plot_path = Path(plots_dir) / f"{8 + i:02d}_correlacao_idade_{slug}.png"
        plt.savefig(plot_path, dpi=120)
        plt.close(fig)
        print(f"  💾 {plot_path}")

        resultados[slug] = result_df

    return resultados


def matriz_redundancia(
    df: pd.DataFrame,
    plots_dir: str = "outputs/plots",
    results_dir: str = "outputs/results/dataset",
    threshold: float = _REDUNDANCY_THRESHOLD,
) -> pd.DataFrame:
    """
    Matriz de correlação (Pearson) entre TODOS os atributos, sobre o
    dataset inteiro (todas as fontes) — aqui o objetivo não é medir efeito
    de idade, é detectar redundância entre atributos.
    """
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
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

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=6)
    ax.set_title("Matriz de correlação entre atributos linguísticos")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plot_path = Path(plots_dir) / "10_matriz_correlacao_atributos.png"
    plt.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"  💾 {plot_path}")

    return corr


def correlacao_com_classe(
    df: pd.DataFrame,
    plots_dir: str = "outputs/plots",
    results_dir: str = "outputs/results/dataset",
) -> pd.DataFrame:
    """
    Correlaciona cada atributo diretamente com a classe binária (underage),
    sobre o dataset INTEIRO (todas as fontes) — point-biserial correlation
    (= Pearson entre uma variável contínua e uma binária 0/1: menor=1,
    maior=0). É a versão numérica da tabela de médias por classe já vista
    em feature_eda() (build_and_explore.py), só que expressa como
    correlação, pra ficar comparável em magnitude com as correlações
    por fonte de correlacao_com_idade().

    IMPORTANTE — isso responde uma pergunta DIFERENTE da correlação por
    fonte: aqui é "o atributo ajuda a separar menor de maior NESTE
    dataset?" (relevante pra performance do classificador), não "o
    atributo reflete idade de fato?" (relevante pra validade do achado).
    Como underage é 100% colineado com source (cada fonte é só uma
    classe), um atributo pode ter |r| alto aqui só por capturar gênero
    textual — é esperado que vários atributos tenham |r| bem maior aqui
    do que dentro de qualquer fonte isolada, e isso não é contradição:
    é exatamente o confundimento classe/fonte já documentado, só que
    quantificado. Os dois números lado a lado (este + correlacao_com_idade)
    são o retrato mais completo de cada atributo.
    """
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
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

    top = result_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#d62728" if v < 0 else "#1f77b4" for v in top["pearson_r"]]
    ax.barh(top["atributo"], top["pearson_r"], color=colors)
    ax.set_xlabel("Correlação de Pearson (point-biserial) com a classe (menor=1)")
    ax.set_title("Correlação atributo × classe menor/maior — dataset inteiro")
    ax.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plot_path = Path(plots_dir) / "11_correlacao_classe_underage.png"
    plt.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"  💾 {plot_path}")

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

    correlacao_com_idade(df)
    matriz_redundancia(df)
    correlacao_com_classe(df)

    print(f"\n⏱️  Tempo total de execução: {time.perf_counter() - _t0:.1f}s")
