"""
src/modeling/split_data.py

Divide o dataset final (já limpo) em treino/validação/teste, com dois
cuidados metodológicos centrais para a confiabilidade dos experimentos:

  1. Split AGRUPADO por documento/autor/sessão (group_id): todas as
     sentenças de uma mesma redação (Essay-BR, Redações do 5º ano) ou
     todas as utterances de uma mesma sessão do CHILDES-PT ficam no MESMO
     conjunto (treino, validação OU teste) — nunca divididas entre eles.
     Sem isso, o modelo poderia "decorar" o vocabulário/estilo de um autor
     específico visto no treino e se beneficiar disso artificialmente no
     teste (vazamento de dados / data leakage).
  2. Split ESTRATIFICADO pela classe-alvo (underage): a proporção de
     menores/maiores é preservada em cada partição, dentro do possível
     dado o agrupamento.

Como os grupos têm tamanhos bem diferentes (uma review da B2W = 1 linha;
uma sessão do CHILDES-PT pode ter dezenas de utterances), a proporção
70/15/15 configurada é uma META aproximada: grupos inteiros são alocados
a cada partição até que o número de LINHAS acumuladas se aproxime do
alvo. As proporções realmente obtidas são reportadas — ver report_split().

Pré-requisito: rodar antes src/exploration/build_and_explore.py, que gera
data/final/textage_pt_prepared.parquet (dataset limpo + group_id + atributos
linguísticos de src/features/).

Etapa adicional (13/08/2026, pedido do orientador): antes de dividir,
src.modeling.tokenize_for_model.prepare_model_text() gera a coluna
"text_model" (sem pontuação/emoji/marcadores de risada) e reaplica o
filtro de [3, 100] tokens reais (contados via spaCy) sobre esse texto
normalizado — ver esse módulo para os detalhes e o achado sobre perda
desproporcional no CHILDES-PT. Desde 18/09/2026 esse mesmo filtro (min=3,
max=100, contagem real via spaCy) já é aplicado também na limpeza
principal (src/cleaning/clean_text.py, seção 6.3) — textage_pt.csv já sai
filtrado por esse critério; a reaplicação aqui só remove os poucos casos
em que a normalização extra (tirar pontuação/risada) encurta a entrada o
suficiente pra cruzar o limite de novo.

Saídas em data/final/:
  - textage_pt_splits.csv   → dataset completo (já filtrado por tokens) +
                               colunas group_id e split (auditoria/reprodutibilidade)
  - textage_pt_train.csv    → partição de treino: schema Tabela 1 + atributos
                               linguísticos (src/features/) + text_model/n_tokens_model —
                               os transformers usam a coluna "text" (natural, com
                               pontuação), o baseline clássico usa "text_model"
                               (só tokens) para o TF-IDF
  - textage_pt_val.csv      → idem, partição de validação
  - textage_pt_test.csv     → idem, partição de teste
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Garante que 'src.modeling' seja importável mesmo rodando o script direto
# (python src/modeling/split_data.py), igual ao padrão já usado em
# src/exploration/build_and_explore.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.modeling.tokenize_for_model import prepare_model_text  # noqa: E402


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _assign_groups_to_splits(group_sizes: pd.Series, ratios: dict, seed: int) -> dict:
    """
    Decide a qual partição (train/val/test) cada grupo pertence, alocando
    grupos embaralhados até que o nº de LINHAS acumuladas se aproxime da
    proporção-alvo de cada partição. Mantém grupos inteiros (sem split
    interno), o que é o que evita vazamento de dados.
    """
    rng = np.random.default_rng(seed)
    groups = group_sizes.index.to_numpy().copy()
    rng.shuffle(groups)

    total = group_sizes.sum()
    target_train = ratios["train"] * total
    target_val = ratios["validation"] * total

    assignment = {}
    acc_train = acc_val = 0
    for g in groups:
        size = group_sizes[g]
        if acc_train == 0 or acc_train + size <= target_train:
            assignment[g] = "train"
            acc_train += size
        elif acc_val == 0 or acc_val + size <= target_val:
            assignment[g] = "val"
            acc_val += size
        else:
            assignment[g] = "test"
    return assignment


def grouped_stratified_split(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Aplica split agrupado (por group_id) e estratificado (por underage).
    Retorna o dataframe original com uma coluna "split" adicionada
    (valores: "train", "val", "test").
    """
    if "group_id" not in df.columns:
        raise ValueError(
            "Coluna 'group_id' ausente — use data/final/textage_pt_prepared.parquet "
            "(gerado por src/exploration/build_and_explore.py), não o CSV público."
        )

    split_cfg = config["split"]
    ratios = {
        "train": split_cfg["train"],
        "validation": split_cfg["validation"],
        "test": split_cfg["test"],
    }
    seed = split_cfg.get("random_seed", 42)

    df = df.copy()
    # dtype=object explícito e com o mesmo índice de df — evita erro de cast
    # ao atribuir strings depois via .loc (visto em pandas mais recentes,
    # que são estritos sobre coerção de tipo em atribuições parciais).
    df["split"] = pd.Series(pd.NA, index=df.index, dtype="object")

    # Aloca grupos separadamente para cada estrato, depois une. Até a
    # v0.1.0 o estrato era só a classe (underage); desde a v0.2.0
    # (split.stratify_by_source) é fonte × classe, para que cada fonte
    # apareça em treino/validação/teste na mesma proporção — senão uma fonte
    # com poucos grupos grandes (ex.: PEUL-1980, 45 falantes) pode cair
    # quase inteira em uma partição só, e a avaliação por fonte fica frágil.
    estratos = ["source", "underage"] if split_cfg.get("stratify_by_source") else ["underage"]
    for _, subset in df.groupby(estratos):
        group_sizes = subset.groupby("group_id").size()
        assignment = _assign_groups_to_splits(group_sizes, ratios, seed)
        df.loc[subset.index, "split"] = subset["group_id"].map(assignment)

    return df


def report_split(df: pd.DataFrame) -> None:
    print("\n📐 RELATÓRIO DO SPLIT (agrupado por autor/documento + estratificado)")
    total = len(df)
    for split_name in ["train", "val", "test"]:
        subset = df[df["split"] == split_name]
        n = len(subset)
        if n == 0:
            continue
        n_minor = int(subset["underage"].sum())
        n_groups = subset["group_id"].nunique()
        print(
            f"  {split_name:5s}: {n:>8,} linhas ({n/total*100:5.1f}%)  |  "
            f"{n_groups:>6,} grupos  |  "
            f"menores: {n_minor:>7,} ({n_minor/n*100:5.1f}%)"
        )

    print("\n  Distribuição por fonte em cada split (%  de linhas da fonte em cada partição):")
    dist = df.groupby(["source", "split"]).size().unstack(fill_value=0)
    dist_pct = dist.div(dist.sum(axis=1), axis=0).mul(100).round(1)
    print(dist_pct.to_string())

    print("\n  Linhas por fonte × classe em cada split (menor / total):")
    tab = df.groupby(["source", "split"])["underage"].agg(["sum", "size"])
    tab = (tab["sum"].astype(int).astype(str) + " / " + tab["size"].astype(str)).unstack(fill_value="0 / 0")
    print(tab[[c for c in ["train", "val", "test"] if c in tab.columns]].to_string())

    # Verificação de integridade: nenhum grupo deve aparecer em mais de um split
    leak = df.groupby("group_id")["split"].nunique()
    n_leaks = int((leak > 1).sum())
    status = "OK — nenhum vazamento detectado" if n_leaks == 0 else "⚠️  ALERTA — revisar lógica do split!"
    print(f"\n  Verificação de vazamento entre partições: {n_leaks} grupo(s) em mais de um split ({status})")


def save_splits(df: pd.DataFrame, out_dir: str = "data/final") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Arquivo completo com group_id e split (auditoria/reprodutibilidade)
    full_path = out_path / "textage_pt_splits.csv"
    df.to_csv(full_path, index=False)
    print(f"\n💾 {full_path}  ({len(df):,} linhas, com group_id e split — não é o dataset público)")

    # Arquivos por partição: schema público (Tabela 1) + todos os atributos
    # de src/features/ (menos group_id/split, que são só controle interno).
    # Os atributos extras são ignorados pelos transformers (BERTimbau/
    # mDeBERTa, que usam só a coluna "text") e ficam disponíveis pro
    # baseline clássico (Naive Bayes + TF-IDF + atributos).
    model_cols = [c for c in df.columns if c not in ("group_id", "split")]
    for split_name in ["train", "val", "test"]:
        subset = df[df["split"] == split_name][model_cols]
        fname = out_path / f"textage_pt_{split_name}.csv"
        subset.to_csv(fname, index=False)
        print(f"💾 {fname}  ({len(subset):,} linhas, {len(model_cols)} colunas)")

    save_public_splits(df, out_dir)


# Nome das fontes na versão publicada, igual ao do artigo (os identificadores internos não mudam)
NOMES_PUBLICOS = {"Redações do 5º ano": "PROPOR 2024", "B2W-Reviews": "B2W-Reviews01"}


def save_public_splits(df: pd.DataFrame, out_dir: str = "data/final") -> None:
    """Versão publicada: um arquivo por partição, só com as colunas da tabela de estrutura do artigo."""
    pub_path = Path(out_dir) / "publico"
    pub_path.mkdir(parents=True, exist_ok=True)
    for split_name in ["train", "val", "test"]:
        subset = df[df["split"] == split_name][["text", "underage", "source"]].copy()
        subset["source"] = subset["source"].replace(NOMES_PUBLICOS)
        for ext in ("csv", "parquet"):
            fname = pub_path / f"textage_pt_{split_name}.{ext}"
            subset.to_csv(fname, index=False) if ext == "csv" else subset.to_parquet(fname, index=False)
        print(f"💾 {pub_path}/textage_pt_{split_name}.{{csv,parquet}}  ({len(subset):,} linhas, 3 colunas)")


if __name__ == "__main__":
    import time
    _t0 = time.perf_counter()

    config = load_config()
    prepared_path = Path(config["output"]["dataset_final"]).parent / "textage_pt_prepared.parquet"

    if not prepared_path.exists():
        raise FileNotFoundError(
            f"'{prepared_path}' não encontrado. Rode primeiro: "
            f"python src/exploration/build_and_explore.py"
        )

    print(f"📂 Carregando '{prepared_path}'...")
    df = pd.read_parquet(prepared_path)
    print(f"  {len(df):,} linhas, {df['group_id'].nunique():,} grupos únicos")

    print("\n🔤 Preparando texto pro modelo (tokens — pedido do orientador)...")
    df = prepare_model_text(df)

    df_split = grouped_stratified_split(df, config)
    report_split(df_split)
    save_splits(df_split)

    print(f"\n⏱️  Tempo total de execução: {time.perf_counter() - _t0:.1f}s")
