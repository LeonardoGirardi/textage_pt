"""
src/exploration/build_and_explore.py

Consolida todas as fontes processadas no dataset final TextAge-PT,
aplica a limpeza da seção 6.3 e realiza análise exploratória completa.

Schema da Tabela 1 (seção 6.5): text, underage, age, source, language.
Fontes da seção 6.1: CHILDES-PT, Essay-BR, Redações 5º ano, B2W-Reviews01.

Também extrai atributos linguísticos/estilométricos (src/features/), pedidos
pelo orientador para complementar o texto bruto — tanto como possíveis
atributos extras para o baseline clássico quanto como evidência exploratória
de diferenças entre menores e maiores de idade.

Saídas:
  - data/final/textage_pt.csv / .parquet   → dataset público (schema Tabela 1,
    SEM os atributos extras — mantém a Tabela 1 do artigo intacta)
  - data/final/textage_pt_prepared.parquet → mesmo dataset + group_id + todos
    os atributos extras (src/features/extract_features.py), usado por
    src/modeling/split_data.py para gerar os splits já com atributos
    (não faz parte do dataset publicado).
"""

import json
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import yaml

# Garante que 'src.cleaning'/'src.features' sejam importáveis mesmo quando o
# script é executado diretamente (python src/exploration/build_and_explore.py),
# caso em que apenas a pasta do próprio script entraria no sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.cleaning.clean_text import clean_dataframe, print_report  # noqa: E402
from src.features.extract_features import (  # noqa: E402
    extract_style_features,
    extract_content_features,
    extract_pos_features,
    FEATURE_COLUMNS,
)

try:
    from wordcloud import WordCloud
    HAS_WC = True
except ImportError:
    HAS_WC = False
    print("⚠️  wordcloud não instalado — word clouds serão pulados")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Consolidação
# ---------------------------------------------------------------------------

# Identificadores emitidos pelos scripts de coleta → label de exibição.
# Alinhado às quatro fontes da metodologia (seção 6.1).
SOURCE_LABELS = {
    "childes_pt":  "CHILDES-PT",
    "essay_br":    "Essay-BR",
    "essays_5ano": "Redações do 5º ano",
    "b2w_reviews": "B2W-Reviews",
    "coral_brasil": "C-ORAL-BRASIL",
    "discurso_gramatica": "Discurso & Gramática",
}

def build_dataset(config: dict) -> pd.DataFrame:
    """Une todos os CSVs processados em um único dataset final."""
    processed_dir = Path("data/processed")
    csv_files = sorted(processed_dir.glob("*.csv"))

    # Exclui o arquivo de output final
    final_name = Path(config["output"]["dataset_final"]).name
    csv_files = [f for f in csv_files if f.name != final_name]

    if not csv_files:
        print("⚠️  Nenhum arquivo processado encontrado em data/processed/")
        return pd.DataFrame()

    print("📂 Carregando fontes:")
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            print(f"  ✓ {f.name:25s}: {len(df):>8,} linhas")
            dfs.append(df)
        except Exception as e:
            print(f"  ✗ {f.name}: {e}")

    if not dfs:
        return pd.DataFrame()

    df_final = pd.concat(dfs, ignore_index=True)

    # Garante schema da Tabela 1: text, underage, age, source, language
    # + group_id (metadado interno de agrupamento por autor/documento/sessão,
    # usado apenas pelo split treino/val/teste — não faz parte da Tabela 1
    # publicada; ver save_dataset() e src/modeling/split_data.py).
    schema_cols = ["text", "underage", "age", "source", "language", "group_id"]
    for col in schema_cols:
        if col not in df_final.columns:
            df_final[col] = None
    df_final = df_final[schema_cols]

    df_final["language"] = df_final["language"].fillna("pt-BR")
    df_final["underage"] = df_final["underage"].astype(bool)

    # Aplica labels amigáveis para gráficos e análises
    df_final["source"] = df_final["source"].map(SOURCE_LABELS).fillna(df_final["source"])

    # Limpeza pós-concatenação: remove textos nulos ou vazios
    df_final = df_final[df_final["text"].notna()]
    df_final["text"] = df_final["text"].astype(str).str.strip()
    df_final = df_final[df_final["text"].str.len() > 0]

    # Remoção de duplicatas globais (seção 6.3 prevê dedupe por fonte;
    # aqui o dedupe global pós-concat funciona como rede de segurança)
    before = len(df_final)
    df_final = df_final.drop_duplicates(subset=["text"]).reset_index(drop=True)
    removed = before - len(df_final)

    print(f"\n  Duplicatas pós-merge  : {removed:,}")
    print(f"  Dataset final         : {len(df_final):,} entradas")

    # Embaralha as linhas (a concatenação acima deixa o dataset em blocos
    # contíguos por fonte, o que atrapalha qualquer inspeção manual/amostragem
    # em sequência). Seed fixa (mesma de configs/config.yaml → split.random_seed)
    # só por reprodutibilidade — não afeta o split treino/val/teste, que é
    # feito por group_id em src/modeling/split_data.py, não por ordem de linha.
    seed = config.get("split", {}).get("random_seed", 42)
    df_final = df_final.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df_final


def save_dataset(df: pd.DataFrame, config: dict):
    """Salva dataset final em CSV (formato da metodologia) e Parquet (acessório)."""
    out_csv  = Path(config["output"]["dataset_final"])
    out_parq = Path(config["output"]["dataset_parquet"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_csv, index=False)
    df.to_parquet(out_parq, index=False)
    print(f"\n💾 Dataset salvo:")
    print(f"   CSV     : {out_csv}  ({out_csv.stat().st_size / 1024**2:.1f} MB)")
    print(f"   Parquet : {out_parq} ({out_parq.stat().st_size / 1024**2:.1f} MB)")


# ---------------------------------------------------------------------------
# Análise Exploratória
# ---------------------------------------------------------------------------

def eda(df: pd.DataFrame, plots_dir: str = "outputs/plots"):
    """Gera estatísticas e gráficos exploratórios."""
    Path(plots_dir).mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("  ANÁLISE EXPLORATÓRIA — TextAge-PT")
    print("=" * 55)

    # ---------- 1. Visão geral ----------
    total      = len(df)
    n_underage = int(df["underage"].sum())
    n_ofage    = total - n_underage

    print(f"\n📊 VISÃO GERAL")
    print(f"  Total de entradas    : {total:,}")
    print(f"  Menor de idade (<18) : {n_underage:,}  ({n_underage/total*100:.1f}%)")
    print(f"  Maior de idade (≥18) : {n_ofage:,}  ({n_ofage/total*100:.1f}%)")
    if n_underage > 0:
        print(f"  Razão adultos/menores: {n_ofage/n_underage:.1f}x")

    # ---------- 2. Por fonte ----------
    print(f"\n📊 DISTRIBUIÇÃO POR FONTE")
    source_counts = (
        df.groupby(["source", "underage"])
        .size()
        .unstack(fill_value=0)
        # reindex garante presença de ambas as colunas booleanas sem
        # acionar a ambiguidade de máscara de linhas do pandas
        .reindex(columns=[False, True], fill_value=0)
    )
    source_counts.columns = ["Maior (≥18)", "Menor (<18)"]
    source_counts["Total"]      = source_counts.sum(axis=1)
    source_counts["% do total"] = (source_counts["Total"] / total * 100).round(1)
    print(source_counts.sort_values("Total", ascending=False).to_string())

    # ---------- 3. Distribuição de idades ----------
    df_com_idade = df[df["age"].notna()].copy()
    df_com_idade["age"] = pd.to_numeric(df_com_idade["age"], errors="coerce")
    df_com_idade = df_com_idade[df_com_idade["age"].notna()]

    print(f"\n📊 DISTRIBUIÇÃO DE IDADES (fontes com idade)")
    print(f"  Entradas com idade   : {len(df_com_idade):,} ({len(df_com_idade)/total*100:.1f}%)")
    if not df_com_idade.empty:
        print(f"  Faixa etária         : {int(df_com_idade['age'].min())}–{int(df_com_idade['age'].max())} anos")
        print(f"  Média                : {df_com_idade['age'].mean():.1f} anos")

    # ---------- 4. Comprimento ----------
    df["n_words"] = df["text"].str.split().str.len()
    print(f"\n📏 COMPRIMENTO DAS ENTRADAS (palavras)")
    stats = df.groupby("underage")["n_words"].describe().round(1)
    stats.index = ["Maior (≥18)", "Menor (<18)"]
    print(stats[["mean", "std", "min", "50%", "max"]].to_string())

    # ---------- 5. Vocabulário ----------
    print(f"\n📝 VOCABULÁRIO")
    for label, tag in [(True, "Menor (<18)"), (False, "Maior (≥18)")]:
        subset = df[df["underage"] == label]["text"]
        words  = " ".join(subset.dropna()).lower().split()
        if words:
            unique = len(set(words))
            print(f"  {tag:15s}: {len(words):>10,} palavras | {unique:>8,} únicas | ratio {unique/len(words):.3f}")

    # ---------- 6. Gráficos ----------
    _plot_overview(df, total, n_underage, n_ofage, plots_dir)
    _plot_sources(df, plots_dir)
    _plot_length(df, plots_dir)
    if not df_com_idade.empty:
        _plot_age_dist(df_com_idade, plots_dir)
    if HAS_WC:
        _plot_wordclouds(df, plots_dir)

    print(f"\n✅ Gráficos salvos em '{plots_dir}/'")


def _plot_overview(df, total, n_underage, n_ofage, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("TextAge-PT — Visão Geral", fontsize=14, fontweight="bold")

    axes[0].pie(
        [n_underage, n_ofage],
        labels=["Menor (<18)", "Maior (≥18)"],
        autopct="%1.1f%%",
        colors=["#FF6B6B", "#4ECDC4"],
        startangle=90,
        textprops={"fontsize": 11},
    )
    axes[0].set_title("Distribuição por classe")

    source_total = df.groupby("source")["underage"].agg(
        menores="sum", total="count"
    ).reset_index()
    source_total["adultos"] = source_total["total"] - source_total["menores"]
    source_total = source_total.sort_values("total", ascending=True)

    axes[1].barh(source_total["source"], source_total["adultos"],
                 color="#4ECDC4", label="Maior (≥18)")
    axes[1].barh(source_total["source"], source_total["menores"],
                 left=source_total["adultos"], color="#FF6B6B", label="Menor (<18)")
    axes[1].set_xlabel("Entradas")
    axes[1].set_title("Entradas por fonte")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{plots_dir}/01_visao_geral.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_sources(df, plots_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    source_counts = df["source"].value_counts()

    colors = []
    for s in source_counts.index:
        pct_minor = df[df["source"] == s]["underage"].mean()
        colors.append("#FF6B6B" if pct_minor > 0.5 else "#4ECDC4")

    source_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="white")
    ax.set_title(
        "Entradas por fonte\n(vermelho = predomina menores, verde = predomina adultos)",
        fontsize=12,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Entradas")
    ax.tick_params(axis="x", rotation=30)
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height()):,}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/02_por_fonte.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_length(df, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Comprimento das entradas", fontsize=13, fontweight="bold")

    df_plot = df[df["n_words"] <= 200].copy()
    for label, tag, color in [
        (True,  "Menor (<18)", "#FF6B6B"),
        (False, "Maior (≥18)", "#4ECDC4"),
    ]:
        subset = df_plot[df_plot["underage"] == label]["n_words"]
        axes[0].hist(subset, bins=50, alpha=0.6, label=tag, color=color)
        axes[1].boxplot(
            subset,
            positions=[0 if label else 1],
            patch_artist=True,
            boxprops=dict(facecolor=color, alpha=0.6),
        )

    axes[0].set_xlabel("Número de palavras")
    axes[0].set_ylabel("Frequência")
    axes[0].set_title("Histograma")
    axes[0].legend()

    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Menor (<18)", "Maior (≥18)"])
    axes[1].set_ylabel("Número de palavras")
    axes[1].set_title("Boxplot")

    plt.tight_layout()
    plt.savefig(f"{plots_dir}/03_comprimento.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_age_dist(df_com_idade, plots_dir):
    fig, ax = plt.subplots(figsize=(12, 4))
    age_counts = df_com_idade["age"].astype(int).value_counts().sort_index()
    colors = ["#FF6B6B" if age < 18 else "#4ECDC4" for age in age_counts.index]
    age_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="white", width=0.8)

    ages_list = list(age_counts.index)
    has_minor = any(a < 18 for a in ages_list)
    has_adult = any(a >= 18 for a in ages_list)
    if has_minor and has_adult:
        last_minor_idx = max(i for i, a in enumerate(ages_list) if a < 18)
        ax.axvline(
            x=last_minor_idx + 0.5, color="black", linestyle="--",
            linewidth=1.5, label="corte: 18 anos (ECA)",
        )
        ax.legend()

    ax.set_title(
        "Distribuição por idade (fontes com idade anotada)\n(vermelho = menores, verde = adultos)",
        fontsize=12,
    )
    ax.set_xlabel("Idade (anos)")
    ax.set_ylabel("Entradas")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/04_distribuicao_idades.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_wordclouds(df, plots_dir):
    stopwords_pt = {
        "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "com",
        "uma", "os", "no", "se", "na", "por", "mais", "as", "dos", "como",
        "mas", "ao", "ele", "das", "à", "seu", "sua", "ou", "quando", "muito",
        "nos", "já", "eu", "também", "só", "pelo", "pela", "até", "isso",
        "ela", "entre", "depois", "sem", "mesmo", "aos", "seus", "quem",
        "nas", "me", "esse", "eles", "você", "essa", "num", "nem", "suas",
        "meu", "às", "minha", "numa", "pelos", "elas", "havia", "seja",
        "qual", "será", "nós", "tenho", "lhe", "deles", "essas", "esses",
        "pelas", "este", "dele", "tu", "te", "vocês", "vos", "lhes", "meus",
        "minhas", "teu", "tua", "teus", "tuas", "nosso", "nossa", "nossos",
        "nossas", "dela", "delas", "esta", "estes", "estas", "aquele",
        "aquela", "aqueles", "aquelas", "isto", "aquilo", "estou", "está",
        "estamos", "estão", "estive", "estava", "foram", "ser", "ter",
    }

    for label in [True, False]:
        tag    = "menores" if label else "adultos"
        subset = df[df["underage"] == label]["text"].dropna()
        if subset.empty:
            continue
        subset = subset.sample(min(10_000, len(subset)), random_state=42)
        text   = " ".join(subset.tolist()).lower()
        if not text.strip():
            continue
        wc = WordCloud(
            width=1000, height=500,
            background_color="white",
            colormap="RdYlBu" if label else "viridis",
            max_words=150,
            stopwords=stopwords_pt,
        ).generate(text)
        plt.figure(figsize=(12, 6))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Palavras mais frequentes — {tag}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/05_wordcloud_{tag}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Word cloud salvo: {plots_dir}/05_wordcloud_{tag}.png")


# ---------------------------------------------------------------------------
# Análise comparativa dos atributos linguísticos (menor vs. maior de idade)
# ---------------------------------------------------------------------------

def feature_eda(df: pd.DataFrame, plots_dir: str = "outputs/plots") -> pd.DataFrame:
    """
    Compara a distribuição de cada atributo de src/features/ entre menores
    e maiores de idade — evidência exploratória para a seção de resultados
    do artigo (na linha de schler:2006 / pennebaker:2003 / rangel:2013).

    Retorna a tabela de médias por classe (também impressa no console) e
    salva um gráfico com os atributos mais interpretáveis.
    """
    # is_numeric_dtype também é True para bool — verifica bool primeiro e
    # exclui, senão as colunas booleanas entram duplicadas na lista.
    bool_feats = [c for c in FEATURE_COLUMNS if pd.api.types.is_bool_dtype(df[c])]
    numeric_feats = [
        c for c in FEATURE_COLUMNS
        if pd.api.types.is_numeric_dtype(df[c]) and c not in bool_feats
    ]

    resumo = df.groupby("underage")[numeric_feats + bool_feats].mean().T
    # groupby(bool) ordena as colunas como False, True — renomeia para clareza
    resumo = resumo.rename(columns={False: "Maior (≥18)", True: "Menor (<18)"})
    resumo["diferença (menor − maior)"] = resumo["Menor (<18)"] - resumo["Maior (≥18)"]

    print("\n📊 ATRIBUTOS LINGUÍSTICOS — MÉDIA POR CLASSE")
    print(resumo.round(4).to_string())

    # Gráfico: alguns dos atributos mais interpretáveis, lado a lado
    destaque = [
        "type_token_ratio", "avg_sentence_length", "uppercase_ratio",
        "first_person_ratio", "laughter_marker", "avg_syllables_per_word",
    ]
    destaque = [f for f in destaque if f in resumo.index]
    if destaque:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle("Atributos linguísticos por classe (menor vs. maior de idade)",
                     fontsize=14, fontweight="bold")
        for ax, feat in zip(axes.flat, destaque):
            valores = [resumo.loc[feat, "Menor (<18)"], resumo.loc[feat, "Maior (≥18)"]]
            ax.bar(["Menor (<18)", "Maior (≥18)"], valores,
                   color=["#FF6B6B", "#4ECDC4"])
            ax.set_title(feat)
        plt.tight_layout()
        Path(plots_dir).mkdir(parents=True, exist_ok=True)
        out = f"{plots_dir}/06_atributos_linguisticos.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n✅ Gráfico de atributos salvo em '{out}'")

    return resumo


def feature_eda_by_source(df: pd.DataFrame, plots_dir: str = "outputs/plots") -> pd.DataFrame:
    """
    Compara a distribuição de cada atributo por FONTE (não por classe).

    Evidência de que a classe `underage` está confundida com a fonte (cada
    fonte pertence inteiramente a uma classe — ver seção de resultados):
    se Essay-BR e CHILDES-PT, ambas "menor de idade", diferem entre si tanto
    quanto de B2W-Reviews ("maior de idade"), as diferenças reportadas em
    feature_eda() refletem gênero textual mais do que idade propriamente.
    """
    bool_feats = [c for c in FEATURE_COLUMNS if pd.api.types.is_bool_dtype(df[c])]
    numeric_feats = [
        c for c in FEATURE_COLUMNS
        if pd.api.types.is_numeric_dtype(df[c]) and c not in bool_feats
    ]

    resumo = df.groupby("source")[numeric_feats + bool_feats].mean().T

    print("\n📊 ATRIBUTOS LINGUÍSTICOS — MÉDIA POR FONTE")
    print("   (compare Essay-BR e CHILDES-PT: ambas são 'menor de idade', mas fontes distintas)")
    print(resumo.round(4).to_string())

    destaque = [
        "type_token_ratio", "avg_sentence_length", "uppercase_ratio",
        "first_person_ratio", "laughter_marker", "avg_syllables_per_word",
    ]
    destaque = [f for f in destaque if f in resumo.index]
    fontes = list(resumo.columns)
    cores = ["#FF6B6B", "#FFA94D", "#4ECDC4", "#845EF7"][: len(fontes)]

    if destaque:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        fig.suptitle(
            "Atributos linguísticos por FONTE — Essay-BR e CHILDES-PT são ambas\n"
            "'menor de idade', mas divergem tanto quanto de B2W ('maior de idade')",
            fontsize=13, fontweight="bold",
        )
        for ax, feat in zip(axes.flat, destaque):
            valores = [resumo.loc[feat, f] for f in fontes]
            ax.bar(fontes, valores, color=cores)
            ax.set_title(feat, fontsize=10)
            ax.tick_params(axis="x", rotation=25, labelsize=8)
        plt.tight_layout()
        Path(plots_dir).mkdir(parents=True, exist_ok=True)
        out = f"{plots_dir}/07_atributos_por_fonte.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n✅ Gráfico de atributos por fonte salvo em '{out}'")

    return resumo


if __name__ == "__main__":
    import time
    _t_start = time.perf_counter()

    config = load_config()

    print("🔨 Consolidando dataset...")
    _t0 = time.perf_counter()
    df = build_dataset(config)
    print(f"  ⏱️  Consolidação: {time.perf_counter() - _t0:.1f}s")
    if df.empty:
        exit(0)

    print("\n🎨 Extraindo atributos de estilo (texto bruto, antes da limpeza)...")
    df = extract_style_features(df)

    print("\n🧹 Aplicando limpeza (seção 6.3)...")
    df, clean_report, discarded_lang = clean_dataframe(df, config)
    print_report(clean_report)

    # Persiste o relatório de limpeza — antes só ia pro console e se perdia
    # a cada rerun (build_tabela_atributos.py, por exemplo, tinha os números
    # fixos de uma execução específica porque não havia de onde lê-los).
    report_path = Path("outputs/results/dataset/relatorio_limpeza.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(clean_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"💾 Relatório de limpeza salvo em '{report_path}'")

    if df.empty:
        print("⚠️  Dataset vazio após limpeza — abortando.")
        exit(0)

    print("\n📐 Extraindo atributos de conteúdo (texto limpo)...")
    df = extract_content_features(df)

    print("\n🧠 Extraindo atributos de POS/tempo verbal (spaCy — etapa mais lenta)...")
    df = extract_pos_features(df)

    # Salva amostra do que foi descartado pelo filtro de idioma, para
    # auditoria manual (langdetect é pouco confiável em textos muito curtos
    # — vale checar se não está descartando português legítimo por engano).
    if not discarded_lang.empty:
        diag_dir = Path("outputs/results/dataset")
        diag_dir.mkdir(parents=True, exist_ok=True)
        # Loop manual em vez de groupby().apply(): mais robusto entre versões
        # do pandas (apply() com group_keys mudou de comportamento em relação
        # a incluir/excluir a coluna de agrupamento em versões recentes).
        _samples = [
            g.sample(min(50, len(g)), random_state=42)
            for _, g in discarded_lang.groupby("source")
        ]
        sample = pd.concat(_samples, ignore_index=True) if _samples else discarded_lang.iloc[0:0]
        sample_path = diag_dir / "amostra_descartadas_idioma.csv"
        sample[["text", "source", "age"]].to_csv(sample_path, index=False)
        print(f"\n🔎 Amostra de entradas descartadas por idioma salva em '{sample_path}' "
              f"(para auditoria — confira se são realmente não-português)")

    # Salva versão "preparada" (com group_id + atributos extras) usada pelo
    # split treino/val/teste. Não é o dataset publicado — é um artefato
    # intermediário do pipeline, mais rico que a Tabela 1 do artigo.
    prepared_path = Path(config["output"]["dataset_final"]).parent / "textage_pt_prepared.parquet"
    prepared_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(prepared_path, index=False)
    print(f"\n💾 Dataset preparado (com group_id + atributos) salvo em '{prepared_path}'")

    # Dataset público, no schema exato da Tabela 1 do artigo — sem group_id
    # nem os atributos extras (esses ficam só no "prepared", para não alterar
    # a Tabela 1 já descrita no artigo).
    df_public = df.drop(columns=["group_id"] + FEATURE_COLUMNS)
    save_dataset(df_public, config)
    eda(df_public)

    print("\n📊 Comparando atributos entre menores e maiores de idade...")
    feature_eda(df, plots_dir="outputs/plots")

    print("\n📊 Comparando atributos por fonte (evidência do confundimento classe/fonte)...")
    feature_eda_by_source(df, plots_dir="outputs/plots")

    print(f"\n⏱️  Tempo total de execução: {time.perf_counter() - _t_start:.1f}s")