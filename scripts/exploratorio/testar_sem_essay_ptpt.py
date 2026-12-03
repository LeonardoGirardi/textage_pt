"""
scripts/exploratorio/testar_sem_essay_ptpt.py

Pergunta: como fica o dataset sem o Essay-BR e sem o português europeu
(PT-PT) do CHILDES-PT, e quais tetos do lado maior compensam a perda de
~24 mil entradas do lado menor?

O CHILDES-PT mistura corpora do Brasil (AlegreLong, AlegreX, Florianopolis)
e de Portugal (Santos, PereiraFreitas, CCF). O corpus de cada sessão vem do
cabeçalho @ID do .cha. Sem o PT-PT, o corte de 27 mil do coletor deixa de
fazer sentido: os corpora brasileiros entram inteiros (~9,2 mil antes da
limpeza).

Protocolo (em memória; data/ e configs/config.yaml não mudam): o mesmo de
scripts/artigo/testar_tetos.py (split agrupado e estratificado, tetos dentro de
cada partição, TF-IDF + NB, RL e SVM), com 5 seeds e as métricas com todas as
fontes no treino medidas na validação.

Configurações:
  R_v2_atual       : referência, dataset v0.2.0 com os tetos atuais
  A_tetos_atuais   : sem Essay-BR e PT-PT; tetos do lado maior da v0.2.0
                     (classes ~61/39)
  A_pesos          : A com pesos de classe (class_weight="balanced"; no NB,
                     fit_prior=False)
  B_b2w_reduzido   : A com o B2W cortado até igualar as classes
  C_maior_nivelado : A com teto único nas 4 fontes de maiores (nível que
                     iguala as classes)

Uso:
    python scripts/exploratorio/testar_sem_essay_ptpt.py                    # seeds 42 1 2 3 4
    python scripts/exploratorio/testar_sem_essay_ptpt.py --seeds 42

Gera: outputs/results/sem_essay_ptpt/sem_essay_ptpt.{txt,csv}
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import src.tetos as tt  # noqa: E402  (PART, P e ALGORITMOS são reescritos neste módulo)
from src.cleaning.clean_text import clean_dataframe  # noqa: E402
from src.collection import collect_childes_pt  # noqa: E402
from src.exploration.build_and_explore import build_dataset, load_config  # noqa: E402
from src.modeling.split_data import grouped_stratified_split  # noqa: E402
from src.modeling.tokenize_for_model import prepare_model_text  # noqa: E402

CORPORA_PTPT = {"Santos", "PereiraFreitas", "CCF"}
RAW_CHILDES = Path("data/raw/childes_pt")
OUT_DIR = Path("outputs/results/sem_essay_ptpt")
ALGORITMOS_PESOS = {
    "Naive Bayes": lambda: MultinomialNB(fit_prior=False),
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "SVM linear": lambda: LinearSVC(random_state=tt.SEED, class_weight="balanced"),
}


def corpus_childes(group_id: str) -> str:
    """Corpus CHILDES da sessão (2º campo do @ID do .cha)."""
    cha = RAW_CHILDES / group_id.split("::", 1)[1]
    with open(cha, encoding="utf-8", errors="ignore") as f:
        for linha in f:
            if linha.startswith("@ID"):
                return linha.split("|")[1]
    return "?"


def childes_br() -> Path:
    """CHILDES-PT inteiro (sem o corte de 27 mil), só com os corpora brasileiros."""
    destino = OUT_DIR / "childes_br.csv"
    if destino.exists():
        return destino
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = collect_childes_pt.collect_childes(output_path=str(OUT_DIR / "childes_completo.csv"))
    corpus = df["group_id"].map({g: corpus_childes(g) for g in df["group_id"].unique()})
    print(corpus.value_counts().to_string())
    df[~corpus.isin(CORPORA_PTPT)].to_csv(destino, index=False)
    return destino


def montar(config: dict) -> pd.DataFrame:
    return prepare_model_text(clean_dataframe(build_dataset(config), config)[0])


def configuracoes_v3(n: pd.Series) -> dict:
    """n = linhas por (fonte, underage) na base sem Essay-BR e PT-PT, sem tetos."""
    atuais = {("B2W-Reviews", False): 30_000, ("C-ORAL-BRASIL", False): 13_000,
              ("PEUL-1980", False): 9_000, ("SP2010", False): 9_000}
    menor = int(n.xs(True, level="underage").sum())
    maior_sem_b2w = sum(min(n.get((f, False), 0), atuais.get((f, False), 10**9))
                        for f in n.xs(False, level="underage").index if f != "B2W-Reviews")
    fixos = sum(v for (f, u), v in n.items() if not u and f not in tt.MAIOR_NIVELAVEL)
    c = tt.nivel_agua({f: n[(f, False)] for f in tt.MAIOR_NIVELAVEL}, menor - fixos)
    return {
        "A_tetos_atuais": atuais,
        "A_pesos": atuais,
        "B_b2w_reduzido": atuais | {("B2W-Reviews", False): menor - maior_sem_b2w},
        "C_maior_nivelado": {(f, False): int(c) for f in tt.MAIOR_NIVELAVEL},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
    seeds = ap.parse_args().seeds
    tt.PART, tt.P = "val", "val"
    t0 = time.perf_counter()

    config = load_config()
    config_v3 = copy.deepcopy(config)
    del config_v3["sources"]["essay_br"]
    config_v3["sources"]["childes_pt"]["processed_path"] = str(childes_br())

    print("🔨 Base v0.2.0 (referência), sem tetos...", flush=True)
    base_v2 = montar(config)
    print("🔨 Base sem Essay-BR e PT-PT, sem tetos...", flush=True)
    base_v3 = montar(config_v3)
    n_v3 = base_v3.groupby(["source", "underage"]).size()
    cfgs = {"R_v2_atual": (base_v2, tt.configuracoes(base_v2.groupby(["source", "underage"]).size())["A_v2_atual"])}
    cfgs |= {nome: (base_v3, tetos) for nome, tetos in configuracoes_v3(n_v3).items()}
    print(f"  v2: {len(base_v2):,} | v3: {len(base_v3):,} linhas sem tetos ({time.perf_counter() - t0:.0f}s)")

    linhas, comp = [], {}
    algoritmos = tt.ALGORITMOS
    for seed in seeds:
        config["split"]["random_seed"] = seed
        splits = {"v2": grouped_stratified_split(base_v2, config), "v3": grouped_stratified_split(base_v3, config)}
        for nome, (base, tetos) in cfgs.items():
            d = tt.aplicar(splits["v2" if base is base_v2 else "v3"], tetos, seed)
            comp[nome] = d.groupby(["source", "underage"]).size().unstack(fill_value=0)
            tt.ALGORITMOS = ALGORITMOS_PESOS if nome == "A_pesos" else algoritmos
            r = tt.avaliar(d, config["modeling"]["baseline"], t0, f"{nome} s{seed}")
            r.insert(0, "menor_pct", d["underage"].mean())
            r.insert(0, "n", len(d))
            r.insert(0, "config", nome)
            r.insert(0, "seed", seed)
            linhas.append(r)
    tt.ALGORITMOS = algoritmos

    df_r = pd.concat(linhas).rename_axis("algoritmo").reset_index().rename(columns={"loso_media_9": "loso_media"})
    # LOSO médio nas fontes em comum (sem o Essay-BR), para comparar com a referência
    comuns = [c for c in df_r.columns if c.startswith("loso_") and c not in ("loso_media", "loso_Essay-BR")]
    df_r["loso_media_comuns"] = df_r[comuns].mean(axis=1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_r.to_csv(OUT_DIR / "sem_essay_ptpt.csv", index=False)

    metricas = ["n", "menor_pct", "f1_val", "loso_media_comuns", "val_Discurso & Gramática", "val_PEUL-1980",
                "val_CHILDES-PT", "loso_CHILDES-PT"]
    por_seed = df_r.groupby(["config", "seed"])[metricas].mean()
    resumo = por_seed.groupby("config").agg(["mean", "std"])
    delta = (por_seed - por_seed.xs("A_tetos_atuais", level="config")).groupby("config").agg(["mean", "min", "max"])
    loso = df_r.groupby("config")[[c for c in df_r.columns if c.startswith("loso_")]].mean()

    rel = [f"Sem Essay-BR e sem PT-PT ({len(seeds)} splits, seeds {seeds}); métricas com todas as fontes no treino "
           "medidas na validação; cada valor = média dos 3 algoritmos", ""]
    for nome, (_, tetos) in cfgs.items():
        desc = ", ".join(f"{f} {'menor' if u else 'maior'}: {t:,}" for (f, u), t in tetos.items())
        rel += [f"--- {nome}: tetos {{{desc}}} (composição da última seed) ---",
                comp[nome].rename(columns={False: "maior", True: "menor"}).to_string(), ""]
    rel += ["=== média ± desvio entre splits ===", resumo.to_string(float_format="%.3f"), "",
            "=== diferença para A_tetos_atuais no mesmo split (média, mín, máx) ===",
            delta.drop(columns=["n", "menor_pct"], level=0).to_string(float_format="%+.3f"), "",
            "=== LOSO por fonte (média dos 3 algoritmos e das seeds) ===", loso.T.to_string(float_format="%.3f"), ""]
    (OUT_DIR / "sem_essay_ptpt.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/sem_essay_ptpt.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
