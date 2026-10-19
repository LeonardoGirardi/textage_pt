"""
src/fontes.py

Lista única das fontes do dataset oficial, usada pelos experimentos de
scripts/ (leave-one-source-out, comparações por fonte). Antes cada script
tinha a própria lista com as 6 fontes da v0.1.0; na v0.2.0
(24/09/2026, docs/dataset_v2.md) eram 9; desde a v0.3.0 (19/10/2026,
sem o Essay-BR) são 8.

  - FONTES_MENOR: só menores (por construção da fonte);
  - FONTES_MAIOR: só ou quase só maiores (B2W e C-ORAL têm poucos menores reais);
  - FONTES_MISTAS: menores e maiores no mesmo gênero, com idade exata
    (as mais informativas sobre idade, porque a fonte não entrega a classe).

FONTES_V1 e FONTES_V2 guardam as fontes da v0.1.0 e da v0.2.0, para comparar
com resultados antigos.
"""

FONTES_MENOR = ["CHILDES-PT", "Redações do 5º ano", "Olimpíada"]
FONTES_MAIOR = ["B2W-Reviews", "C-ORAL-BRASIL", "SP2010"]
FONTES_MISTAS = ["Discurso & Gramática", "PEUL-1980"]
TODAS_FONTES = FONTES_MENOR + FONTES_MAIOR + FONTES_MISTAS

FONTES_V2 = ["CHILDES-PT", "Essay-BR", "Redações do 5º ano", "Olimpíada"] + FONTES_MAIOR + FONTES_MISTAS
FONTES_V1 = ["CHILDES-PT", "Essay-BR", "Redações do 5º ano", "B2W-Reviews", "C-ORAL-BRASIL", "Discurso & Gramática"]

MODALIDADE = {
    "CHILDES-PT": "fala", "PEUL-1980": "fala", "C-ORAL-BRASIL": "fala", "SP2010": "fala",
    "Essay-BR": "escrita", "Redações do 5º ano": "escrita", "Olimpíada": "escrita", "B2W-Reviews": "escrita",
    "Discurso & Gramática": "mista",
}


def fontes_presentes(df, fontes=TODAS_FONTES) -> list:
    """As fontes da lista que aparecem em df["source"], na ordem da lista (serve para v1 e v2)."""
    presentes = set(df["source"])
    return [f for f in fontes if f in presentes]
