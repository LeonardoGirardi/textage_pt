"""
scripts/exploratorio/testar_reducao_essay_br.py

Continuação de scripts/exploratorio/testar_sem_essay_br.py: em vez de só "com" ou
"sem" Essay-BR, testa níveis intermediários (0, 2.500, 5.000, 10.000,
15.000 e todos os textos do Essay-BR no treino) para ver se existe um
ponto em que o Essay-BR para de atrapalhar a generalização sem deixar a
classe "menor" dependente de uma fonte só (sem ele, o CHILDES-PT vira 68%
da classe).

Protocolo igual à comparação principal de testar_sem_essay_br.py:
  - mantém N textos do Essay-BR no treino (amostragem aleatória, seed 42);
  - corta só adultos do B2W (seed 42) até as classes ficarem 50/50;
    menores reais do B2W, C-ORAL-BRASIL e Discurso & Gramática ficam inteiros;
  - balanceia UMA vez e roda o leave-one-source-out das outras 5 fontes
    sobre esse conjunto (sem rebalancear por rodada), como no dataset atual.

Teste exploratório: não altera o dataset (tudo em memória). F1 medido na
validação sem as linhas do Essay-BR, igual para todos os níveis.

Uso:
    python scripts/exploratorio/testar_reducao_essay_br.py

Lê: data/final/textage_pt_{train,val}.csv
Gera: outputs/results/sem_essay_br/reducao_essay_br.{txt,csv}
      (gráficos: scripts/exploratorio/gerar_graficos.py -> outputs/plots/sem_essay_br/)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
ESSAY = "Essay-BR"
NIVEIS = [0, 2_500, 5_000, None]  # None = todos os textos do Essay-BR no treino (7.000 na v0.2.0; eram ~21 mil na v0.1.0)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fontes import TODAS_FONTES  # noqa: E402  (lista única de fontes, v0.2.0)

OUTRAS_FONTES = [f for f in TODAS_FONTES if f != "Essay-BR"]
ALGORITMOS = {
    "Naive Bayes": lambda: MultinomialNB(),
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
    "SVM linear": lambda: LinearSVC(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
}
OUT_DIR = Path("outputs/results/sem_essay_br")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def montar(train: pd.DataFrame, n_essay) -> pd.DataFrame:
    """Mantém n_essay textos do Essay-BR e corta só adultos do B2W até 50/50."""
    essay = train[train["source"] == ESSAY]
    if n_essay is not None:
        essay = essay.sample(n=min(n_essay, len(essay)), random_state=SEED)
    tr = pd.concat([train[train["source"] != ESSAY], essay])
    excesso = int((~tr["underage"]).sum() - tr["underage"].sum())
    if excesso > 0:
        b2w_adulto = tr[(tr["source"] == "B2W-Reviews") & (~tr["underage"])]
        tr = tr.drop(index=b2w_adulto.sample(n=min(excesso, len(b2w_adulto)), random_state=SEED).index)
    return tr


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    val_sem_essay = val[val["source"] != ESSAY]

    linhas, composicao = [], []
    for nivel in NIVEIS:
        base = montar(train, nivel)
        n_essay = int((base["source"] == ESSAY).sum())
        menores = base[base["underage"]]
        maiores = base[~base["underage"]]
        composicao.append({
            "n_essay": n_essay, "textos": len(base), "menor": len(menores), "maior": len(maiores),
            "b2w_adultos": int(((base["source"] == "B2W-Reviews") & ~base["underage"]).sum()),
            "fonte_dominante_menor": menores["source"].value_counts(normalize=True).idxmax(),
            "pct_dominante_menor": float(menores["source"].value_counts(normalize=True).max()),
            "fonte_dominante_maior": maiores["source"].value_counts(normalize=True).idxmax(),
            "pct_dominante_maior": float(maiores["source"].value_counts(normalize=True).max()),
        })
        rodadas = [("todas", base, val_sem_essay)] + [
            (f, base[base["source"] != f], val[val["source"] == f]) for f in OUTRAS_FONTES]
        res = {a: {} for a in ALGORITMOS}
        for rodada, tr, va in rodadas:
            vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
            X_tr = vec.fit_transform(tr["text_model"].astype(str))
            X_va = vec.transform(va["text_model"].astype(str))
            y_tr, y_va = tr["underage"].astype(int), va["underage"].astype(int).to_numpy()
            for nome, fabrica in ALGORITMOS.items():
                pred = fabrica().fit(X_tr, y_tr).predict(X_va)
                if rodada == "todas":
                    res[nome]["f1_val_sem_essay"] = f1_score(y_va, pred, average="macro")
                else:
                    res[nome][f"loso_{rodada}"] = float((pred == y_va).mean())
            print(f"  [Essay-BR={n_essay:>6,}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        for nome, r in res.items():
            r["loso_media"] = float(np.mean([r[f"loso_{f}"] for f in OUTRAS_FONTES]))
            linhas.append({"n_essay": n_essay, "algoritmo": nome, **r})

    df = pd.DataFrame(linhas)
    df = df[["n_essay", "algoritmo", "f1_val_sem_essay", "loso_media"] + [f"loso_{f}" for f in OUTRAS_FONTES]]
    comp = pd.DataFrame(composicao)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "reducao_essay_br.csv", index=False)
    comp.to_csv(OUT_DIR / "reducao_essay_br_composicao.csv", index=False)

    rel = [f"Redução do Essay-BR no treino: LOSO das outras {len(OUTRAS_FONTES)} fontes (balanceado 50/50 cortando adultos do B2W)",
           f"TF-IDF max_features={max_features:,}, ngram_range={ngram_range}", "",
           "Composição do treino em cada nível:", comp.to_string(index=False, float_format="%.3f"), "",
           "f1_val_sem_essay = F1 macro na validação sem Essay-BR; loso_* = acerto na fonte excluída", ""]
    for a in ALGORITMOS:
        rel += [f"=== {a} ===", df[df["algoritmo"] == a].drop(columns="algoritmo").to_string(index=False, float_format="%.4f"), ""]
    (OUT_DIR / "reducao_essay_br.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/reducao_essay_br.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
