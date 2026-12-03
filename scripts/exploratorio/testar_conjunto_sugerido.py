"""
scripts/exploratorio/testar_conjunto_sugerido.py

Pergunta: o conjunto sugerido por scripts/exploratorio/testar_cada_fonte_nova.py
(Olimpíada + PEUL-1980 + SP2010) chega perto do ganho de "todas as fontes"
com menos queda de F1? E o SP2010 acrescenta algo sobre Olimpíada + PEUL?

Mesmo protocolo e mesma preparação de testar_cada_fonte_nova.py (importado
de lá). As variantes "+todas" e cada fonte sozinha estão em
outputs/results/cada_fonte_nova/ (mesma seed, resultados determinísticos).
Teste exploratório: nada em data/ muda.

Uso:
    python scripts/exploratorio/testar_conjunto_sugerido.py

Gera: outputs/results/cada_fonte_nova/conjunto_sugerido.{txt,csv}
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from testar_cada_fonte_nova import main  # noqa: E402

VARIANTES = {
    "atual": [],
    "+Olimpíada+PEUL": ["Olimpíada", "PEUL-1980"],
    "+Olimpíada+PEUL+SP2010": ["Olimpíada", "PEUL-1980", "SP2010"],
}

if __name__ == "__main__":
    main(VARIANTES, "conjunto_sugerido", "Conjunto sugerido (Olimpíada + PEUL-1980 + SP2010)")
