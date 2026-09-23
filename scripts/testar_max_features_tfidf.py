"""
scripts/testar_max_features_tfidf.py

Pedido do orientador: justificar o max_features=50.000 do TF-IDF testando
outros valores e plotando o resultado.

Pra cada teto de vocabulário (500 ... sem teto) mede três coisas:
  1. F1 macro na validação (treino com todas as fontes) — o número "de
     sempre" do baseline.
  2. Recall médio da fonte excluída no leave-one-source-out (mesma lógica
     de scripts/ablacao_leave_one_source_out.py: treina sem a fonte X,
     mede o acerto na fonte X da validação, média nas 6 fontes) — mede se
     o tamanho do vocabulário muda o quanto o modelo depende da fonte.
  3. Cobertura: % das ocorrências de uni+bigramas do treino que caem
     dentro do vocabulário escolhido (os N termos mais frequentes, mesmo
     critério do TfidfVectorizer). É o argumento de "por que 50k basta".

Mesmo modelo do baseline (TF-IDF + MultinomialNB, ngram_range do config).
Usa só treino + validação (teste reservado).

Uso:
    python scripts/testar_max_features_tfidf.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/varredura_max_features.txt
      outputs/results/tfidf_naive_bayes/varredura_max_features.csv
      outputs/results/tfidf_naive_bayes/varredura_max_features.png
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB

TODAS_FONTES = [
    "CHILDES-PT", "Essay-BR", "Redações do 5º ano",
    "B2W-Reviews", "C-ORAL-BRASIL", "Discurso & Gramática",
]
VALORES = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, None]
OUT_DIR = Path("outputs/results/tfidf_naive_bayes")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def treinar_prever(train, val, max_features, ngram_range):
    vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = vec.fit_transform(train["text_model"].astype(str))
    clf = MultinomialNB().fit(X_train, train["underage"].astype(int))
    return clf.predict(vec.transform(val["text_model"].astype(str))), len(vec.vocabulary_)


def main():
    t0 = time.perf_counter()
    ngram_range = tuple(load_config()["modeling"]["baseline"]["ngram_range"])

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    y_val = val["underage"].astype(int).to_numpy()
    print(f"train: {len(train):,} | val: {len(val):,}")

    # cobertura: frequência de cada termo no treino, ordenada (desc)
    counts = CountVectorizer(ngram_range=ngram_range).fit_transform(train["text_model"].astype(str))
    freq = np.sort(np.asarray(counts.sum(axis=0)).ravel())[::-1]
    cum = np.cumsum(freq) / freq.sum()
    vocab_total = len(freq)
    hapax = int((freq == 1).sum())
    print(f"vocabulário total: {vocab_total:,} termos ({hapax:,} aparecem 1 vez só)")

    linhas = []
    for mf in VALORES:
        pred, n_vocab = treinar_prever(train, val, mf, ngram_range)
        f1 = f1_score(y_val, pred, average="macro")

        recalls = {}
        for fonte in TODAS_FONTES:
            sub_val = val[val["source"] == fonte]
            p, _ = treinar_prever(train[train["source"] != fonte], sub_val, mf, ngram_range)
            recalls[fonte] = float((p == sub_val["underage"].astype(int).to_numpy()).mean())

        linha = {
            "max_features": "sem teto" if mf is None else mf,
            "vocab": n_vocab,
            "cobertura": float(cum[min(n_vocab, vocab_total) - 1]),
            "f1_val": f1,
            "loso_media": float(np.mean(list(recalls.values()))),
            **{f"loso_{f}": r for f, r in recalls.items()},
        }
        linhas.append(linha)
        print(f"  {str(linha['max_features']):>9} | vocab {n_vocab:>7,} | cobertura {linha['cobertura']:.3f} "
              f"| F1 val {f1:.4f} | LOSO média {linha['loso_media']:.4f}")

    df = pd.DataFrame(linhas)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "varredura_max_features.csv", index=False)

    rel = [
        "Varredura de max_features no TF-IDF + Naive Bayes",
        f"ngram_range={ngram_range} | treino {len(train):,} | validação {len(val):,}",
        f"Vocabulário total do treino: {vocab_total:,} termos, dos quais {hapax:,} "
        f"({hapax / vocab_total:.1%}) aparecem uma única vez.",
        "cobertura = % das ocorrências de uni+bigramas do treino dentro do vocabulário",
        "loso_media = acerto médio na fonte excluída do treino (6 rodadas)",
        "",
        df[["max_features", "vocab", "cobertura", "f1_val", "loso_media"]].to_string(index=False, float_format="%.4f"),
        "",
        "LOSO por fonte:",
        df[["max_features"] + [f"loso_{f}" for f in TODAS_FONTES]].to_string(index=False, float_format="%.3f"),
    ]
    (OUT_DIR / "varredura_max_features.txt").write_text("\n".join(rel), encoding="utf-8")

    plotar(df, vocab_total)
    print(f"\n💾 Resultados em {OUT_DIR}/varredura_max_features.*  ({time.perf_counter() - t0:.0f}s)")


def plotar(df: pd.DataFrame, vocab_total: int):
    azul, laranja, texto, texto2, grade = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
    x = df["vocab"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.grid(True, color=grade, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grade)
        ax.tick_params(colors=texto2, labelsize=9)
        ax.axvline(50_000, color=texto2, linestyle=":", linewidth=1)
        ax.set_xlabel("Tamanho do vocabulário (nº de features, escala log)", color=texto2, fontsize=9)

    ax1.plot(x, df["f1_val"], color=azul, linewidth=2, marker="o", markersize=6)
    ax1.plot(x, df["loso_media"], color=laranja, linewidth=2, marker="o", markersize=6)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Métrica", color=texto2, fontsize=9)
    ax1.set_title("Desempenho x tamanho do vocabulário", loc="left", color=texto, fontsize=11)
    ax1.annotate("F1 macro (validação)", (x[-1], df["f1_val"].iloc[-1]), xytext=(-4, 8),
                 textcoords="offset points", ha="right", color=texto, fontsize=9)
    ax1.annotate("Acerto na fonte excluída (LOSO, média)", (x[-1], df["loso_media"].iloc[-1]),
                 xytext=(-4, -16), textcoords="offset points", ha="right", color=texto, fontsize=9)
    ax1.text(50_000, 0.02, " 50k (atual)", color=texto2, fontsize=8)

    ax2.plot(x, df["cobertura"] * 100, color=azul, linewidth=2, marker="o", markersize=6)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("% das ocorrências de termos cobertas", color=texto2, fontsize=9)
    ax2.set_title(f"Cobertura do corpus (vocabulário total: {vocab_total:,})".replace(",", "."),
                  loc="left", color=texto, fontsize=11)
    i50 = int(np.flatnonzero(df["max_features"].astype(str) == "50000")[0])
    ax2.annotate(f"{df['cobertura'].iloc[i50]:.1%}".replace(".", ","), (x[i50], df["cobertura"].iloc[i50] * 100),
                 xytext=(-6, 8), textcoords="offset points", ha="right", color=texto, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "varredura_max_features.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
