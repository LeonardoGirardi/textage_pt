"""
scripts/exploratorio/amostra_para_orientador.py

Gera uma amostra aleatória de 500 entradas de cada classe (menor/maior),
pedida pelo orientador para revisão manual da qualidade do dataset.

Amostra tirada de data/final/textage_pt.csv — o dataset público já limpo
pela seção 6.3 (filtro de idioma desativado). Ainda NÃO aplica o novo
filtro de mínimo/máximo de tokens (em discussão) — se quiser a amostra já
com esse filtro depois de decidido o teto, é só rodar de novo nesse
momento.

Uso:
    python scripts/exploratorio/amostra_para_orientador.py

Gera: outputs/results/dataset/amostra_orientador_500_por_classe.csv (1000 linhas,
500 "menor" + 500 "maior", embaralhadas juntas)
"""

from pathlib import Path

import pandas as pd

SEED = 42  # mesma seed usada no resto do projeto (split, amostras de auditoria)
N_POR_CLASSE = 500


def main():
    in_path = Path("data/final/textage_pt.csv")
    if not in_path.exists():
        raise FileNotFoundError(f"'{in_path}' não encontrado. Rode antes build_and_explore.py.")

    df = pd.read_csv(in_path, low_memory=False)
    print(f"📂 Dataset: {len(df):,} linhas")

    amostras = []
    for label, tag in [(True, "menor"), (False, "maior")]:
        subset = df[df["underage"] == label]
        n = min(N_POR_CLASSE, len(subset))
        if n < N_POR_CLASSE:
            print(f"  ⚠️  Classe '{tag}' tem só {len(subset):,} entradas — amostra menor que {N_POR_CLASSE}")
        amostra = subset.sample(n=n, random_state=SEED)
        print(f"  {tag:6s}: {n} de {len(subset):,} entradas")
        amostras.append(amostra)

    amostra_final = pd.concat(amostras, ignore_index=True)
    # embaralha as duas classes juntas, pra não vir em dois blocos separados
    amostra_final = amostra_final.sample(frac=1, random_state=SEED).reset_index(drop=True)

    cols = ["text", "underage", "source"]
    cols = [c for c in cols if c in amostra_final.columns]

    out_path = Path("outputs/results/dataset/amostra_orientador_500_por_classe.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    amostra_final[cols].to_csv(out_path, index=False)
    print(f"\n💾 {out_path} ({len(amostra_final):,} linhas)")


if __name__ == "__main__":
    main()
