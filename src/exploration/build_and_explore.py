"""
src/exploration/build_and_explore.py

Consolida todas as fontes processadas no dataset final TextAge-PT
e realiza análise exploratória completa.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yaml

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

# Mapeamento explícito de cada fonte para evitar mistura acidental
SOURCE_META = {
    "childes_010821a":   {"label": "CHILDES-PT",    "underage": True},
    "childes_":          {"label": "CHILDES-PT",    "underage": True},
    "essay_br":          {"label": "Essay-BR",      "underage": True},
    "essays_5ano":       {"label": "Essays 5º ano", "underage": True},
    "b2w_reviews":       {"label": "B2W-Reviews",   "underage": False},
    "blogset_br":        {"label": "BlogSet-BR",    "underage": False},
}

# Nomes amigáveis para exibição
SOURCE_LABELS = {
    "childes_pt.csv":   "CHILDES-PT",
    "essay_br.csv":     "Essay-BR",
    "essays_5ano.csv":  "Essays 5º ano",
    "b2w_adults.csv":   "B2W-Reviews",
    "blogset_br.csv":   "BlogSet-BR",
}


def build_dataset(config: dict) -> pd.DataFrame:
    """Une todos os CSVs processados em um único dataset final."""
    processed_dir = Path("data/processed")
    csv_files = sorted(processed_dir.glob("*.csv"))

    # exclui arquivos de output final para não duplicar
    csv_files = [
        f for f in csv_files
        if f.name != Path(config["output"]["dataset_final"]).name
    ]

    if not csv_files:
        print("⚠️  Nenhum arquivo processado encontrado em data/processed/")
        return pd.DataFrame()

    print("📂 Carregando fontes:")
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            label = SOURCE_LABELS.get(f.name, f.stem)
            print(f"  ✓ {label:20s}: {len(df):>8,} linhas")
            dfs.append(df)
        except Exception as e:
            print(f"  ✗ {f.name}: {e}")

    if not dfs:
        return pd.DataFrame()

    df_final = pd.concat(dfs, ignore_index=True)

    # garante colunas essenciais
    for col in ["sentence", "underage", "source", "language", "age"]:
        if col not in df_final.columns:
            df_final[col] = None

    df_final["language"] = df_final["language"].fillna("pt-BR")
    df_final["underage"] = df_final["underage"].astype(bool)

    # normaliza nomes das fontes para agrupamento nos gráficos
    def normalize_source(s):
        s = str(s)
        if s.startswith("childes_"): return "CHILDES-PT"
        if s == "essay_br":          return "Essay-BR"
        if s == "essays_5ano":       return "Essays 5º ano"
        if s == "b2w_reviews":       return "B2W-Reviews"
        if s == "blogset_br":        return "BlogSet-BR"
        return s
    df_final["source"] = df_final["source"].apply(normalize_source)

    # remove sentenças nulas
    df_final = df_final[df_final["sentence"].notna()]
    df_final["sentence"] = df_final["sentence"].astype(str).str.strip()
    df_final = df_final[df_final["sentence"].str.len() > 0]

    # remove duplicatas globais
    before = len(df_final)
    df_final = df_final.drop_duplicates(subset=["sentence"]).reset_index(drop=True)
    removed = before - len(df_final)

    print(f"\n  Duplicatas removidas  : {removed:,}")
    print(f"  Dataset final         : {len(df_final):,} sentenças")

    return df_final


def save_dataset(df: pd.DataFrame, config: dict):
    """Salva dataset final em CSV e Parquet."""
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
    """Gera estatísticas e gráficos exploratórios completos."""
    Path(plots_dir).mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("  ANÁLISE EXPLORATÓRIA — TextAge-PT")
    print("=" * 55)

    # ---------- 1. Visão geral ----------
    total = len(df)
    n_underage = df["underage"].sum()
    n_ofage    = total - n_underage

    print(f"\n📊 VISÃO GERAL")
    print(f"  Total de sentenças   : {total:,}")
    print(f"  Menor de idade (<18) : {n_underage:,}  ({n_underage/total*100:.1f}%)")
    print(f"  Maior de idade (≥18) : {n_ofage:,}  ({n_ofage/total*100:.1f}%)")
    print(f"  Razão adultos/menores: {n_ofage/n_underage:.1f}x")

    # ---------- 2. Por fonte ----------
    print(f"\n📊 DISTRIBUIÇÃO POR FONTE")
    source_counts = df.groupby(["source", "underage"]).size().unstack(fill_value=0)
    source_counts.columns = ["Maior (≥18)", "Menor (<18)"]
    source_counts["Total"] = source_counts.sum(axis=1)
    source_counts["% do total"] = (source_counts["Total"] / total * 100).round(1)
    print(source_counts.sort_values("Total", ascending=False).to_string())

    # ---------- 3. Distribuição de idades ----------
    df_com_idade = df[df["age"].notna()].copy()
    df_com_idade["age"] = pd.to_numeric(df_com_idade["age"], errors="coerce")

    print(f"\n📊 DISTRIBUIÇÃO DE IDADES (fontes com idade)")
    print(f"  Sentenças com idade  : {len(df_com_idade):,} ({len(df_com_idade)/total*100:.1f}%)")
    if not df_com_idade.empty:
        print(f"  Faixa etária         : {int(df_com_idade['age'].min())}–{int(df_com_idade['age'].max())} anos")
        print(f"  Média                : {df_com_idade['age'].mean():.1f} anos")
        print(f"\n  Contagem por idade:")
        print(df_com_idade["age"].value_counts().sort_index().to_string())

    # ---------- 4. Comprimento de sentenças ----------
    df["n_words"] = df["sentence"].str.split().str.len()
    print(f"\n📏 COMPRIMENTO DAS SENTENÇAS (palavras)")
    stats = df.groupby("underage")["n_words"].describe().round(1)
    stats.index = ["Maior (≥18)", "Menor (<18)"]
    print(stats[["mean", "std", "min", "50%", "max"]].to_string())

    # ---------- 5. Vocabulário ----------
    print(f"\n📝 VOCABULÁRIO")
    for label, tag in [(True, "Menor (<18)"), (False, "Maior (≥18)")]:
        subset = df[df["underage"] == label]["sentence"]
        words = " ".join(subset.dropna()).lower().split()
        unique = len(set(words))
        print(f"  {tag:15s}: {len(words):>10,} palavras | {unique:>8,} únicas | ratio {unique/len(words):.3f}")

    # ---------- 6. Gráficos ----------
    _plot_overview(df, total, n_underage, n_ofage, plots_dir)
    _plot_sources(df, plots_dir)
    _plot_length(df, plots_dir)
    if df_com_idade is not None and not df_com_idade.empty:
        _plot_age_dist(df_com_idade, plots_dir)
    if HAS_WC:
        _plot_wordclouds(df, plots_dir)

    print(f"\n✅ Gráficos salvos em '{plots_dir}/'")


def _plot_overview(df, total, n_underage, n_ofage, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("TextAge-PT — Visão Geral", fontsize=14, fontweight="bold")

    # pizza classes
    axes[0].pie(
        [n_underage, n_ofage],
        labels=["Menor (<18)", "Maior (≥18)"],
        autopct="%1.1f%%",
        colors=["#FF6B6B", "#4ECDC4"],
        startangle=90,
        textprops={"fontsize": 11},
    )
    axes[0].set_title("Distribuição por Classe")

    # barras por fonte
    source_total = df.groupby("source")["underage"].agg(
        menores="sum", total="count"
    ).reset_index()
    source_total["adultos"] = source_total["total"] - source_total["menores"]
    source_total = source_total.sort_values("total", ascending=True)

    axes[1].barh(source_total["source"], source_total["adultos"],
                 color="#4ECDC4", label="Maior (≥18)")
    axes[1].barh(source_total["source"], source_total["menores"],
                 left=source_total["adultos"], color="#FF6B6B", label="Menor (<18)")
    axes[1].set_xlabel("Sentenças")
    axes[1].set_title("Sentenças por Fonte")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{plots_dir}/01_visao_geral.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_sources(df, plots_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    source_counts = df["source"].value_counts()
    colors = ["#FF6B6B" if df[df["source"] == s]["underage"].all()
              else "#4ECDC4" for s in source_counts.index]
    source_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="white")
    ax.set_title("Sentenças por Fonte\n(vermelho=menores, verde=adultos)", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("Sentenças")
    ax.tick_params(axis="x", rotation=30)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/02_por_fonte.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_length(df, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Comprimento das Sentenças", fontsize=13, fontweight="bold")

    df_plot = df[df["n_words"] <= 200].copy()  # remove outliers extremos
    for label, tag, color in [(True, "Menor (<18)", "#FF6B6B"),
                               (False, "Maior (≥18)", "#4ECDC4")]:
        subset = df_plot[df_plot["underage"] == label]["n_words"]
        axes[0].hist(subset, bins=50, alpha=0.6, label=tag, color=color)
        axes[1].boxplot(subset, positions=[0 if label else 1],
                        patch_artist=True,
                        boxprops=dict(facecolor=color, alpha=0.6))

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
    age_counts = df_com_idade["age"].value_counts().sort_index()
    colors = ["#FF6B6B" if age < 18 else "#4ECDC4" for age in age_counts.index]
    age_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="white", width=0.8)
    ax.axvline(x=list(age_counts.index).index(18) - 0.5 if 18 in age_counts.index else None,
               color="black", linestyle="--", linewidth=1.5, label="18 anos")
    ax.set_title("Distribuição por Idade (fontes com idade anotada)\n(vermelho=menores, verde=adultos)",
                 fontsize=12)
    ax.set_xlabel("Idade")
    ax.set_ylabel("Sentenças")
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
        tag = "menores" if label else "adultos"
        subset = df[df["underage"] == label]["sentence"].dropna().sample(
            min(10_000, df[df["underage"] == label].shape[0]), random_state=42
        )
        text = " ".join(subset.tolist()).lower()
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


if __name__ == "__main__":
    config = load_config()

    print("🔨 Consolidando dataset...")
    df = build_dataset(config)
    if df.empty:
        exit(0)

    save_dataset(df, config)
    eda(df)