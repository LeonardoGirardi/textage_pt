"""
scripts/exploratorio/exportar_variantes_dataset.py

Exporta, como arquivos, as variantes do dataset testadas em memória por
scripts/exploratorio/testar_cada_fonte_nova.py e testar_conjunto_sugerido.py, para quem
quiser treinar/avaliar outros modelos nelas (ex.: o orientador).

NÃO altera o dataset oficial: data/final/, configs/config.yaml e
build_and_explore.py continuam iguais. As variantes vão para
data/variantes/<variante>/{train,val,test}.csv.

Montagem de cada variante:
  - fontes originais: exatamente o split oficial (data/final/textage_pt_*.csv);
  - fontes novas: mesma preparação dos testes (normalização do text_model,
    3 a 100 palavras; Olimpíada só Poema, Memórias e Crônica), divididas por
    grupo (falante/texto) pelo mesmo hash dos testes: < 15 → validação,
    15–29 → teste, resto → treino. A validação é a mesma dos testes; o
    treino perde a fatia do teste, então os números podem diferir um pouco
    dos testes em memória;
  - teto por fonte nova: 5.000 adultos no treino e 1.000 na validação e no
    teste (os menores entram inteiros), como nos testes;
  - treino balanceado 50/50 como nos testes (excesso de maiores: corta
    adultos do B2W; excesso de menores: corta Essay-BR; seed 42).
    Validação e teste não são rebalanceados.

Colunas: text, text_model, underage, source. Os atributos
linguísticos do split oficial não vão junto, porque ainda não foram
calculados para as fontes novas (isso só acontece no build oficial).

Uso:
    python scripts/exploratorio/exportar_variantes_dataset.py

Lê: data/final/textage_pt_{train,val,test}.csv,
    data/processed/{olimpiada,sp2010,mupe,nurc_recife,peul_censo1980}.csv
Gera: data/variantes/<variante>/{train,val,test}.csv e data/variantes/LEIAME.md
"""

import sys
import zlib
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.modeling.tokenize_for_model import normalize_for_tokens  # noqa: E402

SEED = 42
COLS = ["text", "text_model", "underage", "source"]
NOVAS = {"olimpiada": "Olimpíada", "sp2010": "SP2010", "mupe": "MuPe", "nurc_recife": "NURC-Recife",
         "peul_censo1980": "PEUL-1980"}
CATEGORIAS_OLIMPIADA = ["poema", "memorias", "cronica"]
TETO = {"train": 5_000, "val": 1_000, "test": 1_000}
VARIANTES = {
    "atual": [],
    "mais_olimpiada": ["Olimpíada"],
    "mais_peul1980": ["PEUL-1980"],
    "mais_sp2010": ["SP2010"],
    "mais_nurc_recife": ["NURC-Recife"],
    "mais_mupe": ["MuPe"],
    "mais_olimpiada_peul": ["Olimpíada", "PEUL-1980"],
    "mais_olimpiada_peul_sp2010": ["Olimpíada", "PEUL-1980", "SP2010"],
    "mais_todas": list(NOVAS.values()),
}
OUT = Path("data/variantes")


def preparar(arquivo: str, nome: str) -> dict:
    df = pd.read_csv(f"data/processed/{arquivo}.csv", low_memory=False)
    if nome == "Olimpíada":
        df = df[df["categoria"].isin(CATEGORIAS_OLIMPIADA)]
    df = df.assign(source=nome, text_model=df["text"].astype(str).map(normalize_for_tokens))
    n = df["text_model"].str.split().str.len()
    df = df[(n >= 3) & (n <= 100)]
    h = df["group_id"].astype(str).map(lambda g: zlib.crc32(g.encode()) % 100)
    partes = {"val": df[h < 15], "test": df[(h >= 15) & (h < 30)], "train": df[h >= 30]}
    out = {}
    for split, p in partes.items():
        adultos = p[~p["underage"]]
        adultos = adultos.sample(n=min(TETO[split], len(adultos)), random_state=SEED)
        out[split] = pd.concat([p[p["underage"]], adultos])[COLS]
    return out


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
    oficial = {s: pd.read_csv(f"data/final/textage_pt_{s}.csv", usecols=COLS, low_memory=False)
               for s in ("train", "val", "test")}
    novas = {nome: preparar(arq, nome) for arq, nome in NOVAS.items()}
    leiame = ["# Variantes do dataset TextAge-PT (exploratórias)", "",
              "Geradas por `scripts/exploratorio/exportar_variantes_dataset.py`. **O dataset oficial (`data/final/`) não muda.**",
              "Cada pasta tem `train.csv`, `val.csv` e `test.csv` com as colunas "
              "`text, text_model, underage, source`.", "",
              "- Fontes originais: split oficial, sem mudança.",
              "- Fontes novas: divididas por falante/texto (sem vazamento); até 5.000 adultos por fonte no treino e "
              "1.000 na validação/teste; menores inteiros. Olimpíada só com Poema, Memórias e Crônica.",
              "- Treino balanceado 50/50 exato (corta adultos do B2W ou Essay-BR, seed 42), como nos testes; por isso "
              "`atual/train.csv` tem 477 linhas do Essay-BR a menos que o oficial (que tem 50,3% de menores). "
              "Validação e teste não são rebalanceados.",
              "- Use `text_model` para treinar (texto normalizado, igual ao pipeline); `text` é o original.",
              "- Resultados de referência: `docs/teste_cada_fonte_nova.md`.", ""]
    for variante, extras in VARIANTES.items():
        d = OUT / variante
        d.mkdir(parents=True, exist_ok=True)
        splits = {s: pd.concat([oficial[s]] + [novas[n][s] for n in extras], ignore_index=True)
                  for s in ("train", "val", "test")}
        splits["train"] = balancear(splits["train"])
        for s, df in splits.items():
            df.to_csv(d / f"{s}.csv", index=False)
        comp = pd.concat({s: df.groupby("source")["underage"].agg(menor="sum", total="size")
                          for s, df in splits.items()}, axis=1).fillna(0).astype(int)
        comp.loc["TOTAL"] = comp.sum()
        leiame += [f"## {variante}", f"Fontes novas: {', '.join(extras) or 'nenhuma (= dataset oficial, só texto)'}", "",
                   "```", comp.to_string(), "```", ""]
        print(f"💾 {d}: " + ", ".join(f"{s} {len(df):,} ({df['underage'].mean():.1%} menor)" for s, df in splits.items()))
    (OUT / "LEIAME.md").write_text("\n".join(leiame), encoding="utf-8")
    print(f"📄 {OUT / 'LEIAME.md'}")


if __name__ == "__main__":
    main()
