"""
scripts/testar_remover_termos_de_fonte.py

Pedido do orientador: "nos datasets em que as palavras são muito
características de uma fonte, fazer um tratamento de forma que essa fonte
possa ser menos detectável pelo algoritmo".

O controle anterior (scripts/testar_tfidf_vocab_compartilhado.py) removia
só termos que aparecem em UMA fonte — critério fraco: um termo presente em
2 fontes ainda pode ser fortemente associado a uma delas. Aqui o critério é
contínuo: ranqueia os termos do TF-IDF pela associação com a FONTE (chi²) e
remove progressivamente os mais associados (0%, 1%, 5% ... 90%).

Duas formas de medir a associação com a fonte:
  - "intra-classe": chi² termo x fonte calculado separadamente dentro de
    cada classe (só textos "menor", depois só "maior") e pega o maior dos
    dois. Captura o que distingue uma fonte de OUTRA FONTE DA MESMA CLASSE
    (ex.: CHILDES vs. Essay-BR, ambos menor) — marcador de fonte "puro",
    sem atacar diretamente o sinal de idade. É o tratamento principal.
  - "geral": chi² termo x fonte ignorando a classe. Como as fontes ainda
    são quase todas de uma classe só, aqui remover "termo de fonte" também
    remove "termo de idade" — serve de comparação.

Pra cada % removido mede:
  - F1 macro de idade na validação (treino com todas as fontes);
  - detectabilidade da fonte: acurácia balanceada de um Naive Bayes que
    tenta prever a FONTE (6 classes, acaso = 1/6 ≈ 0.167) com as features
    que sobraram — o que o tratamento quer derrubar;
  - leave-one-source-out: acerto médio na fonte excluída do treino (o
    ranking de termos é recalculado sem a fonte excluída, sem vazamento).

Modelo: TF-IDF (max_features/ngram_range do config) + classificador escolhido
em --modelo (nb = MultinomialNB, como o baseline; lr = Regressão Logística;
svm = SVM linear). O mesmo algoritmo é usado pra idade e pra prever a fonte. Remover colunas é feito na matriz já vetorizada, seguido de
nova normalização L2 das linhas. Usa só treino + validação.

Uso:
    python scripts/testar_remover_termos_de_fonte.py              # Naive Bayes
    python scripts/testar_remover_termos_de_fonte.py --modelo lr  # Regressão Logística
    python scripts/testar_remover_termos_de_fonte.py --modelo svm # SVM linear

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/tfidf_naive_bayes/remover_termos_de_fonte.{txt,csv,png}   (nb)
      outputs/results/tfidf_algoritmos/remover_termos_de_fonte_{lr,svm}.{txt,csv,png}
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

TODAS_FONTES = [
    "CHILDES-PT", "Essay-BR", "Redações do 5º ano",
    "B2W-Reviews", "C-ORAL-BRASIL", "Discurso & Gramática",
]
PCT_REMOVIDO = [0, 1, 5, 10, 25, 50, 75, 90]
VARIANTES = ["intra-classe", "geral"]
MODELOS = {
    "nb": ("Naive Bayes", lambda: MultinomialNB()),
    "lr": ("Regressão Logística", lambda: LogisticRegression(max_iter=2000)),
    "svm": ("SVM linear", lambda: LinearSVC(random_state=42)),
}


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def score_fonte(X, fonte: np.ndarray, classe: np.ndarray, variante: str) -> np.ndarray:
    """Associação de cada termo com a fonte (chi²; maior = mais marcador de fonte)."""
    if variante == "geral":
        return np.nan_to_num(chi2(X, fonte)[0])
    scores = []
    for c in (0, 1):
        m = classe == c
        if len(np.unique(fonte[m])) >= 2:
            scores.append(np.nan_to_num(chi2(X[m], fonte[m])[0]))
    return np.max(scores, axis=0)


def manter(ordem: np.ndarray, pct: int) -> np.ndarray:
    """Índices das colunas mantidas depois de remover os `pct`% mais associados à fonte."""
    n_remover = int(round(len(ordem) * pct / 100))
    return np.sort(ordem[n_remover:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", choices=MODELOS, default="nb")
    modelo = ap.parse_args().modelo
    nome_modelo, fabrica = MODELOS[modelo]
    if modelo == "nb":
        out_dir, sufixo = Path("outputs/results/tfidf_naive_bayes"), ""
    else:
        out_dir, sufixo = Path("outputs/results/tfidf_algoritmos"), f"_{modelo}"
    base = out_dir / f"remover_termos_de_fonte{sufixo}"

    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    print(f"train: {len(train):,} | val: {len(val):,}")

    res = {(v, p): {} for v in VARIANTES for p in PCT_REMOVIDO}
    exemplos = {}

    rodadas = [("todas", train)] + [(f, train[train["source"] != f]) for f in TODAS_FONTES]
    for rodada, tr in rodadas:
        vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        X_tr = vec.fit_transform(tr["text_model"].astype(str))
        y_tr, f_tr = tr["underage"].astype(int).to_numpy(), tr["source"].to_numpy()
        va = val if rodada == "todas" else val[val["source"] == rodada]
        X_va = vec.transform(va["text_model"].astype(str))
        y_va, f_va = va["underage"].astype(int).to_numpy(), va["source"].to_numpy()

        for variante in VARIANTES:
            ordem = np.argsort(-score_fonte(X_tr, f_tr, y_tr, variante))
            if rodada == "todas":
                exemplos[variante] = vec.get_feature_names_out()[ordem[:25]].tolist()
            for pct in PCT_REMOVIDO:
                cols = manter(ordem, pct)
                Xt, Xv = normalize(X_tr[:, cols]), normalize(X_va[:, cols])
                pred = fabrica().fit(Xt, y_tr).predict(Xv)
                r = res[(variante, pct)]
                if rodada == "todas":
                    r["f1_idade"] = f1_score(y_va, pred, average="macro")
                    pred_f = fabrica().fit(Xt, f_tr).predict(Xv)
                    r["detect_fonte"] = balanced_accuracy_score(f_va, pred_f)
                else:
                    r[f"loso_{rodada}"] = float((pred == y_va).mean())
        print(f"  rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)")

    df = pd.DataFrame([{"variante": v, "pct_removido": p, **r} for (v, p), r in res.items()])
    df["loso_media"] = df[[f"loso_{f}" for f in TODAS_FONTES]].mean(axis=1)
    df = df[["variante", "pct_removido", "f1_idade", "detect_fonte", "loso_media"]
            + [f"loso_{f}" for f in TODAS_FONTES]]

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{base}.csv", index=False)
    rel = [
        f"Remoção progressiva de termos associados à fonte (chi²) — TF-IDF + {nome_modelo}",
        f"max_features={max_features:,}, ngram_range={ngram_range}",
        "f1_idade     = F1 macro menor/maior na validação (treino com todas as fontes)",
        "detect_fonte = acurácia balanceada prevendo a FONTE (6 classes; acaso = 0.167)",
        "loso_media   = acerto médio na fonte excluída do treino (6 rodadas)",
        "",
    ]
    for v in VARIANTES:
        rel += [f"=== variante: {v} ===",
                df[df["variante"] == v].drop(columns="variante").to_string(index=False, float_format="%.4f"),
                f"25 termos mais associados à fonte: {', '.join(exemplos[v])}", ""]
    Path(f"{base}.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))

    plotar(df, nome_modelo, Path(f"{base}.png"))
    print(f"\n💾 {base}.*  ({time.perf_counter() - t0:.0f}s)")


def plotar(df: pd.DataFrame, nome_modelo: str, out_png: Path):
    azul, laranja, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    texto, texto2, grade = "#0b0b0b", "#52514e", "#e4e3df"
    series = [("f1_idade", "F1 idade", azul),
              ("detect_fonte", "Detectabilidade da fonte", laranja),
              ("loso_media", "Acerto na fonte excluída (LOSO)", aqua)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, v in zip(axes, VARIANTES):
        d = df[df["variante"] == v]
        for col, nome, cor in series:
            ax.plot(d["pct_removido"], d[col], color=cor, linewidth=2, marker="o", markersize=6, label=nome)
        ax.axhline(1 / 6, color=texto2, linestyle=":", linewidth=1)
        ax.text(25, 1 / 6 - 0.04, "acaso p/ prever a fonte (1/6)", color=texto2, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f"{nome_modelo} — ranking {v}", loc="left", color=texto, fontsize=11)
        ax.set_xlabel("% dos termos removidos (mais associados à fonte primeiro)", color=texto2, fontsize=9)
        ax.grid(True, color=grade, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grade)
        ax.tick_params(colors=texto2, labelsize=9)
    axes[0].set_ylabel("Métrica", color=texto2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", labelcolor=texto)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
