"""
scripts/artigo/testar_tetos.py

Pergunta: qual configuração de tetos por fonte × classe (configs/config.yaml
→ source_caps) deixa o dataset em melhor condição, antes de rodar os
transformers (caros: a ideia é rodar uma vez só, na versão final)?

Protocolo (em memória; data/final/ não muda):
  1. monta o dataset SEM tetos com o pipeline oficial (build_dataset +
     clean_dataframe + prepare_model_text) e faz o split agrupado e
     estratificado por fonte × classe UMA vez, com todos os dados;
  2. para cada configuração, aplica os tetos DENTRO de cada partição, na
     mesma fração (o split continua ~70/15/15 e os grupos de validação e
     teste são os mesmos em todas as configurações);
  3. TF-IDF (config) + Naive Bayes, Regressão Logística e SVM linear
     (Random Forest fica de fora pelo tempo; nos testes anteriores ele
     segue a mesma ordem dos outros).

Métricas (por que não o F1 geral: ele muda com a composição do teste,
que muda com os tetos):
  - acerto médio por fonte no teste (média simples das 9 fontes);
  - LOSO médio nas 9 fontes (acerto na validação da fonte que saiu do treino);
  - PEUL e D&G no teste: menores e maiores no mesmo gênero (idade sem o
    atalho da fonte);
  - F1 macro no teste, só como registro.

Configurações (lado menor limitado a ~64,7 mil com o Essay-BR em 10 mil):
  A_v2_atual        : tetos da v0.2.0 (fala/escrita ~50/50 em cada classe)
  B_maior_nivelado  : menor = A; maior com teto único por fonte (nível que
                      iguala as classes), tirando o peso do B2W
  C_nivelado_essay20: Essay-BR 20 mil; maior nivelado ao novo total
  D_nivelado_essay5 : Essay-BR 5 mil; maior nivelado ao novo total
  E_sem_tetos       : referência (classes desbalanceadas)

Uso:
    python scripts/artigo/testar_tetos.py                       # split único (seed 42)
    python scripts/artigo/testar_tetos.py --seeds 42 1 2 3 4    # 5 splits: média ± desvio
    python scripts/artigo/testar_tetos.py --seeds 42 1 2 3 4 --particao val   # avalia na validação

Com --particao val, as métricas "com todas as fontes no treino" são medidas na
validação, e não no teste, para que o teste não entre na escolha dos tetos. As
colunas passam a se chamar val_* e os arquivos ganham o sufixo _val.

Com --seeds, o dataset é montado uma vez e, para cada seed, o split e os
sorteios dos tetos são refeitos (mede quanto o resultado varia só pelo sorteio).

Gera: outputs/results/tetos/tetos.{txt,csv} (seed 42) ou
      outputs/results/tetos/tetos_seeds.{txt,csv} (várias seeds)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import src.tetos as modulo_tetos  # noqa: E402  (PART e P são globais dele; avaliar() as lê)
from src.cleaning.clean_text import clean_dataframe  # noqa: E402
from src.exploration.build_and_explore import build_dataset, load_config  # noqa: E402
from src.fontes import TODAS_FONTES  # noqa: E402
from src.modeling.split_data import grouped_stratified_split  # noqa: E402
from src.modeling.tokenize_for_model import prepare_model_text  # noqa: E402
from src.tetos import SEED, aplicar, avaliar, configuracoes  # noqa: E402

OUT_DIR = Path("outputs/results/tetos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    ap.add_argument("--particao", choices=["test", "val"], default="test")
    args = ap.parse_args()
    seeds = args.seeds
    modulo_tetos.PART, modulo_tetos.P = args.particao, ("teste" if args.particao == "test" else "val")
    P = modulo_tetos.P   # alias local, só para as f-strings do relatório
    if seeds != [SEED]:
        return main_seeds(seeds)
    t0 = time.perf_counter()
    config = load_config()
    print("🔨 Montando o dataset SEM tetos (pipeline oficial, sem atributos)...", flush=True)
    df = build_dataset(config)
    df, _, _ = clean_dataframe(df, config)
    df = prepare_model_text(df)
    df = grouped_stratified_split(df, config)
    n = df.groupby(["source", "underage"]).size()
    cfgs = configuracoes(n)
    print(f"  {len(df):,} linhas sem tetos ({time.perf_counter() - t0:.0f}s)", flush=True)

    linhas, comp = [], {}
    for nome, tetos in cfgs.items():
        d = aplicar(df, tetos)
        comp[nome] = d.groupby(["source", "underage"]).size().unstack(fill_value=0)
        tr = d[d["split"] == "train"]
        r = avaliar(d, config["modeling"]["baseline"], t0, nome)
        r.insert(0, "menor_pct_treino", tr["underage"].mean())
        r.insert(0, "n_treino", len(tr))
        r.insert(0, "config", nome)
        linhas.append(r)
    df_r = pd.concat(linhas).rename_axis("algoritmo").reset_index()
    lead = ["config", "algoritmo", "n_treino", "menor_pct_treino", f"acerto_medio_fontes_{P}", "loso_media_9",
            f"{P}_PEUL-1980", f"{P}_Discurso & Gramática", f"f1_{P}"]
    df_r = df_r[lead + [c for c in df_r.columns if c not in lead]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_r.to_csv(OUT_DIR / "tetos.csv", index=False)

    rel = ["Configurações de tetos por fonte × classe (em memória, split fixo, tetos dentro de cada partição)", ""]
    for nome, tetos in cfgs.items():
        desc = ", ".join(f"{f} {'menor' if u else 'maior'}: {t:,}" for (f, u), t in tetos.items()) or "nenhum"
        rel += [f"--- {nome}: tetos {{{desc}}} ---",
                comp[nome].rename(columns={False: "maior", True: "menor"}).to_string(), ""]
    rel += ["=== resumo (média dos 3 algoritmos) ===",
            df_r.groupby("config")[lead[2:]].mean().to_string(float_format="%.3f"), "",
            "=== por algoritmo ===", df_r[lead[:2] + lead[4:]].to_string(index=False, float_format="%.3f"), "",
            "=== LOSO por fonte (SVM linear) ===",
            df_r[df_r["algoritmo"] == "SVM linear"].set_index("config")[[f"loso_{f}" for f in TODAS_FONTES]]
            .to_string(float_format="%.3f"), "",
            "=== acerto no teste por fonte (SVM linear) ===",
            df_r[df_r["algoritmo"] == "SVM linear"].set_index("config")[[f"{P}_{f}" for f in TODAS_FONTES]]
            .to_string(float_format="%.3f"), ""]
    (OUT_DIR / "tetos.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/tetos.*  ({time.perf_counter() - t0:.0f}s)")


def main_seeds(seeds: list[int]):
    """Repete o teste com vários splits (seeds) e resume média ± desvio padrão."""
    t0 = time.perf_counter()
    PART, P = modulo_tetos.PART, modulo_tetos.P   # definidos em main() a partir de --particao
    config = load_config()
    print("🔨 Montando o dataset SEM tetos (pipeline oficial, sem atributos)...", flush=True)
    base = prepare_model_text(clean_dataframe(build_dataset(config), config)[0])
    cfgs = configuracoes(base.groupby(["source", "underage"]).size())
    print(f"  {len(base):,} linhas sem tetos ({time.perf_counter() - t0:.0f}s)", flush=True)

    linhas = []
    for seed in seeds:
        config["split"]["random_seed"] = seed
        df = grouped_stratified_split(base, config)
        for nome, tetos in cfgs.items():
            r = avaliar(aplicar(df, tetos, seed), config["modeling"]["baseline"], t0, f"{nome} s{seed}")
            r.insert(0, "config", nome)
            r.insert(0, "seed", seed)
            linhas.append(r)
    df_r = pd.concat(linhas).rename_axis("algoritmo").reset_index()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sufixo = "" if PART == "test" else "_val"
    df_r.to_csv(OUT_DIR / f"tetos_seeds{sufixo}.csv", index=False)

    metricas = [f"acerto_medio_fontes_{P}", "loso_media_9", f"{P}_Discurso & Gramática", f"{P}_PEUL-1980", f"f1_{P}"]
    # média dos 3 algoritmos em cada seed; depois média ± desvio entre as seeds
    por_seed = df_r.groupby(["config", "seed"])[metricas].mean()
    resumo = por_seed.groupby("config").agg(["mean", "std"])
    # diferença para a A dentro de cada seed (mesmo split): tira a variação comum às configurações
    delta = por_seed - por_seed.xs("A_v2_atual", level="config")
    delta_res = delta.drop(index="A_v2_atual", level="config").groupby("config").agg(["mean", "std", "min", "max"])
    loso_svm = (df_r[df_r["algoritmo"] == "SVM linear"].groupby("config")[[f"loso_{f}" for f in TODAS_FONTES]]
                .agg(["mean", "std"]))

    rel = [f"Tetos por fonte × classe com {len(seeds)} splits (seeds {seeds}); tetos dentro de cada partição; "
           f"métricas com todas as fontes no treino medidas em: {PART}", "",
           "=== média ± desvio entre splits (cada valor = média dos 3 algoritmos) ===",
           resumo.to_string(float_format="%.3f"), "",
           "=== diferença para A_v2_atual no mesmo split (média, desvio, mín, máx) ===",
           delta_res.to_string(float_format="%+.3f"), "",
           "=== por seed ===", por_seed.to_string(float_format="%.3f"), "",
           "=== LOSO por fonte, SVM linear (média ± desvio) ===", loso_svm.to_string(float_format="%.3f"), ""]
    (OUT_DIR / f"tetos_seeds{sufixo}.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n💾 {OUT_DIR}/tetos_seeds{sufixo}.*  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
