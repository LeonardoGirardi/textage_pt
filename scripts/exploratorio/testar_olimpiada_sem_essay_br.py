"""
scripts/exploratorio/testar_olimpiada_sem_essay_br.py

Pergunta: com a Olimpíada de Língua Portuguesa (escrita de menores com série
conhecida pela categoria do concurso), o Essay-BR (rótulo "menor"
presumido) ainda é necessário? E a Olimpíada se sustenta usando só as
categorias com referência segura de idade?

Referência de idade da Olimpíada: não há idade por aluno; a série vem da
categoria (regulamento de cada edição, citado nas apresentações das
coletâneas; ver src/collection/collect_olimpiada.py). Aqui entram só
Poema, Memórias literárias e Crônica (5º ano do EF ao 1º ano do EM, ~10 a
~16 anos pela idade prevista; mesmo com 2 anos de distorção idade-série
ficam abaixo de 18). Artigo de opinião (2º–3º EM, pode ter alunos com 18
anos ou mais) fica de fora de todas as variantes.

Preparação das fontes novas: igual a testar_fala_adulta_nova.py
(normalização do text_model, 3 a 100 palavras, divisão 85/15 por grupo,
teto de adultos por fonte).

Variantes (o balanceamento 50/50 é feito uma vez, antes do LOSO):
  - atual: o treino do dataset oficial;
  - +Olimpíada: excesso de menores cortado do Essay-BR (seed 42);
  - +Olimpíada −Essay-BR: tira o Essay-BR; excesso de maiores cortado dos
    adultos do B2W (seed 42);
  - +Olimpíada −Essay-BR +fala adulta: idem, com SP2010, MuPe e NURC-Recife.

Métricas: F1 macro na validação das fontes do treino de cada variante, e
acurácia por fonte fora do treino. Para as fontes que estão no treino, é o
leave-one-source-out; quando o Essay-BR não está no treino, é a acurácia do
modelo completo na validação do Essay-BR (também uma fonte nunca vista), e
a média das 6 fontes originais continua comparável entre variantes.
Teste exploratório: nada em data/ é alterado.

Uso:
    python scripts/exploratorio/testar_olimpiada_sem_essay_br.py

Lê: data/final/textage_pt_{train,val}.csv, data/processed/{olimpiada,sp2010,mupe,nurc_recife}.csv
Gera: outputs/results/olimpiada/olimpiada_sem_essay_br.{txt,csv}
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.avaliacao import ALGORITMOS, ORIGINAIS, SEED, load_config, preparar_nova  # noqa: E402

NOVAS = {"olimpiada": "Olimpíada", "sp2010": "SP2010", "mupe": "MuPe", "nurc_recife": "NURC-Recife"}
CATEGORIAS_OLIMPIADA = ["poema", "memorias", "cronica"]
VARIANTES = {  # (fontes novas, tira o Essay-BR?)
    "atual": ([], False),
    "+Olimpiada": (["Olimpíada"], False),
    "+Olimpiada-EssayBR": (["Olimpíada"], True),
    "+Olimpiada-EssayBR+fala_adulta": (["Olimpíada", "SP2010", "MuPe", "NURC-Recife"], True),
}
OUT_DIR = Path("outputs/results/olimpiada")


def balancear(tr: pd.DataFrame) -> pd.DataFrame:
    excesso = int((~tr["underage"]).sum() - tr["underage"].sum())
    if excesso > 0:
        alvo = tr[(tr["source"] == "B2W-Reviews") & (~tr["underage"])]
    elif excesso < 0:
        alvo = tr[tr["source"] == "Essay-BR"]
    else:
        return tr
    return tr.drop(index=alvo.sample(n=min(abs(excesso), len(alvo)), random_state=SEED).index)


def main():
    t0 = time.perf_counter()
    cfg = load_config()["modeling"]["baseline"]
    ngram_range, max_features = tuple(cfg["ngram_range"]), cfg["max_features"]
    cols = ["text_model", "underage", "source"]
    train = pd.read_csv("data/final/textage_pt_train.csv", usecols=cols, low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", usecols=cols, low_memory=False)

    novas_tr, novas_va = {}, {}
    for arq, nome in NOVAS.items():
        tr, va = preparar_nova(arq, nome)
        if nome == "Olimpíada":
            tr, va = (x[x["categoria"].isin(CATEGORIAS_OLIMPIADA)] for x in (tr, va))
        novas_tr[nome], novas_va[nome] = tr[cols], va[cols]
        print(f"  {nome}: treino {len(tr):,} ({int(tr['underage'].sum())} menores) | validação {len(va):,}", flush=True)
    val_todas = pd.concat([val] + list(novas_va.values()), ignore_index=True)

    linhas, composicao = [], {}
    for variante, (extras, sem_essay) in VARIANTES.items():
        base = pd.concat([train] + [novas_tr[n] for n in extras], ignore_index=True)
        if sem_essay:
            base = base[base["source"] != "Essay-BR"]
        base = balancear(base)
        composicao[variante] = base.groupby(["source", "underage"]).size().unstack(fill_value=0)
        no_treino = [f for f in ORIGINAIS + extras if f in set(base["source"])]
        fora = [f for f in ORIGINAIS if f not in no_treino]  # avaliadas só com o modelo completo
        va_var = val_todas[val_todas["source"].isin(no_treino)]
        rodadas = [("todas", base, va_var)] + [(f, base[base["source"] != f], va_var[va_var["source"] == f])
                                               for f in no_treino]
        res = {a: {} for a in ALGORITMOS}
        for rodada, tr, va in rodadas:
            vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
            X_tr = vec.fit_transform(tr["text_model"].astype(str))
            y_tr = tr["underage"].astype(int)
            X_va, y_va = vec.transform(va["text_model"].astype(str)), va["underage"].astype(int).to_numpy()
            for nome, fabrica in ALGORITMOS.items():
                modelo = fabrica().fit(X_tr, y_tr)
                pred = modelo.predict(X_va)
                if rodada == "todas":
                    res[nome]["f1_val"] = f1_score(y_va, pred, average="macro")
                    for f in fora:
                        va_f = val_todas[val_todas["source"] == f]
                        pred_f = modelo.predict(vec.transform(va_f["text_model"].astype(str)))
                        res[nome][f"loso_{f}"] = float((pred_f == va_f["underage"].astype(int).to_numpy()).mean())
                else:
                    res[nome][f"loso_{rodada}"] = float((pred == y_va).mean())
            print(f"  [{variante:32s}] rodada '{rodada}' ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        for nome, r in res.items():
            r["loso_media_originais"] = float(np.mean([r[f"loso_{f}"] for f in ORIGINAIS]))
            linhas.append({"variante": variante, "algoritmo": nome, **r})

    df = pd.DataFrame(linhas)
    lead = ["variante", "algoritmo", "f1_val", "loso_media_originais"]
    df = df[lead + [c for c in df.columns if c.startswith("loso_") and c != "loso_media_originais"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "olimpiada_sem_essay_br.csv", index=False)
    rel = ["Olimpíada (Poema, Memórias, Crônica) com e sem o Essay-BR: acurácia por fonte fora do treino",
           f"TF-IDF max_features={max_features:,}, ngram_range={ngram_range}; 50/50 cortando adultos do B2W "
           "(excesso de maiores) ou Essay-BR (excesso de menores)",
           "Artigo de opinião da Olimpíada fora de todas as variantes (2º–3º EM, pode haver alunos com 18+)", ""]
    for v, c in composicao.items():
        rel += [f"--- treino '{v}' (colunas: underage False/True) ---", c.to_string(), ""]
    rel += ["f1_val = F1 macro na validação das fontes do treino da variante; loso_<fonte> = acurácia na fonte "
            "fora do treino (sem Essay-BR no treino, loso_Essay-BR usa o modelo completo); "
            "loso_media_originais = média nas 6 fontes originais", ""]
    for v in VARIANTES:
        rel += [f"=== {v} ===", df[df["variante"] == v].drop(columns="variante").dropna(axis=1, how="all")
                .to_string(index=False, float_format="%.3f"), ""]
    (OUT_DIR / "olimpiada_sem_essay_br.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/olimpiada_sem_essay_br.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
