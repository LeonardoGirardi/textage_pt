"""
scripts/artigo/comparar_algoritmos_atributos.py

Espelho de scripts/exploratorio/comparar_algoritmos_tfidf.py, só que sobre os ATRIBUTOS
LINGUÍSTICOS (39 colunas de src/features/extract_features.py) em vez do
TF-IDF. Conselho do orientador: apresentar TF-IDF + modelos clássicos e
depois atributos + modelos clássicos, com os mesmos algoritmos, para a
comparação ficar lado a lado.

Pra cada algoritmo mede (mesmo protocolo do script de TF-IDF):
  - F1 macro na validação e no teste, treinando com todas as fontes;
  - leave-one-source-out: treina sem a fonte X, mede o acerto na fonte X
    da validação.

Diferenças inevitáveis em relação ao TF-IDF:
  - Naive Bayes é o Gaussiano (os atributos são contínuos e alguns são
    negativos, como os índices de legibilidade; o Multinomial do TF-IDF
    exige contagens não negativas);
  - Naive Bayes, Regressão Logística e SVM usam StandardScaler (atributos
    em escalas muito diferentes: proporções 0-1 e contagens como n_chars);
  - Random Forest com 100 árvores (padrão do scikit-learn), igual aos outros testes de atributos
    (src/modeling/train_classifiers_features.py).

Teste usado só no F1 macro do modelo treinado com todas as fontes.

Uso:
    python scripts/artigo/comparar_algoritmos_atributos.py

Lê: data/final/textage_pt_{train,val,test}.csv
Gera: outputs/results/atributos_linguisticos/comparacao_algoritmos.txt
      outputs/results/atributos_linguisticos/comparacao_algoritmos.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.extract_features import FEATURE_COLUMNS  # noqa: E402
from src.fontes import TODAS_FONTES  # noqa: E402  (lista única de fontes, v0.2.0)
ALGORITMOS = {
    "Naive Bayes": lambda: make_pipeline(StandardScaler(), GaussianNB()),
    "Regressão Logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "SVM linear": lambda: make_pipeline(StandardScaler(), LinearSVC(random_state=SEED, dual=False)),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
}
OUT_DIR = Path("outputs/results/atributos_linguisticos")


def main():
    t0 = time.perf_counter()
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    test = pd.read_csv("data/final/textage_pt_test.csv", low_memory=False)
    print(f"train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")

    # "todas" = treino completo; depois uma rodada por fonte excluída.
    rodadas = [("todas", train)] + [(f, train[train["source"] != f]) for f in TODAS_FONTES]
    resultados = {nome: {} for nome in ALGORITMOS}

    for rodada, tr in rodadas:
        X_tr, y_tr = tr[FEATURE_COLUMNS].astype(float), tr["underage"].astype(int)
        va = val if rodada == "todas" else val[val["source"] == rodada]
        X_va, y_va = va[FEATURE_COLUMNS].astype(float), va["underage"].astype(int).to_numpy()

        for nome, fabrica in ALGORITMOS.items():
            t = time.perf_counter()
            modelo = fabrica().fit(X_tr, y_tr)
            pred = modelo.predict(X_va)
            if rodada == "todas":
                resultados[nome]["f1_val"] = f1_score(y_va, pred, average="macro")
                pred_te = modelo.predict(test[FEATURE_COLUMNS].astype(float))
                resultados[nome]["f1_test"] = f1_score(test["underage"].astype(int), pred_te, average="macro")
            else:
                resultados[nome][f"loso_{rodada}"] = float((pred == y_va).mean())
            print(f"  [{rodada:22s}] {nome:20s} ({time.perf_counter() - t:.0f}s)")

    df = pd.DataFrame(resultados).T
    df["loso_media"] = df[[f"loso_{f}" for f in TODAS_FONTES]].mean(axis=1)
    df = df[["f1_val", "f1_test", "loso_media"] + [f"loso_{f}" for f in TODAS_FONTES]]
    df.index.name = "algoritmo"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "comparacao_algoritmos.csv")
    rel = [
        "Comparação de algoritmos sobre atributos linguísticos",
        f"{len(FEATURE_COLUMNS)} atributos | treino {len(train):,} | validação {len(val):,} | teste {len(test):,}",
        "Naive Bayes = Gaussiano; NB, Regressão Logística e SVM com StandardScaler; Random Forest com 100 árvores (padrão do scikit-learn)",
        "f1_val     = F1 macro na validação, treino com todas as fontes",
        "f1_test    = F1 macro no teste, mesmo modelo",
        "loso_<X>   = acerto na fonte X da validação quando X fica fora do treino",
        f"loso_media = média das {len(TODAS_FONTES)} rodadas",
        "",
        df.to_string(float_format="%.4f"),
    ]
    (OUT_DIR / "comparacao_algoritmos.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/comparacao_algoritmos.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
