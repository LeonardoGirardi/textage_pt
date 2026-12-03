# Teste: o que cada fonte candidata traz sozinha

**Teste exploratório, feito em 24/09/2026. O dataset oficial não foi alterado.** As fontes novas são
adicionadas em memória pelo script; `configs/config.yaml`, `build_and_explore.py` e `data/final/` continuam
como estavam.

- Script: `scripts/exploratorio/testar_cada_fonte_nova.py`, cerca de 34 min em CPU.
- Resultado: `outputs/results/cada_fonte_nova/cada_fonte_nova.{txt,csv}`. A pasta `outputs/` é git-ignored;
  para ter os arquivos de novo, basta rodar o script.

## Pergunta

Os testes anteriores adicionavam as fontes em grupo, por exemplo "fala adulta" = SP2010 + MuPe + NURC. Aqui
cada fonte candidata entra **sozinha** no treino atual. Assim dá para ver o ganho e a perda de cada uma em
cada fonte original e justificar a inclusão (ou não) fonte por fonte.

## Fontes candidatas

| Fonte | Modalidade | Quem | Referência de idade | Coletor |
|---|---|---|---|---|
| Olimpíada | escrita | menores, 5º EF–1º EM (Poema, Memórias, Crônica) | série pela categoria do concurso | `collect_olimpiada.py` |
| SP2010 | fala (entrevista) | adultos | faixa etária do falante | `collect_coraa_adultos.py` |
| MuPe | fala (história de vida) | 287 adultos + 2 adolescentes (16 e 17) | idade exata | `collect_mupe.py` |
| NURC-Recife | fala (norma culta) | adultos | faixa etária do falante | `collect_coraa_adultos.py` |
| **PEUL/Censo 1980** | fala (entrevista) | 14 crianças de 7–14, 3 adolescentes de 15–17, 28 adultos | idade exata por falante | `collect_peul_censo1980.py` (novo) |

### PEUL/Censo 1980

É a Amostra Censo do PEUL/UFRJ, gravada no Rio de Janeiro entre 1980 e 1982. Soma dois projetos:

- a Amostra Censo, com falantes de 15 a 71 anos;
- "Estruturas da Fala e Aquisição da Língua Padrão" (1981), com 16 crianças de 7 a 14 anos entrevistadas em
  escolas municipais.

Detalhes da coleta:

- **Idade:** exata, tirada da tabela da página do PEUL.
- **Falas usadas:** só as do informante ("F-"). As do entrevistador ("E-") ficam de fora porque não têm idade.
- **Resultado:** 31.416 sentenças de 45 falantes. São 10.280 de menores (17 falantes) e 21.136 de adultos.
- **Arquivos inacessíveis:** 16 dos 61 falantes listados têm a transcrição no Google Drive com acesso
  restrito, que pede login. Entre eles estão 4 menores (C22, 17 anos; C23, 15; C59, 9; C60, 9).
- **Ressalva:** as gravações são antigas (1980–82), mas o CHILDES-PT também tem corpora antigos.
- **Importância:** é a única fonte aberta encontrada com **fala espontânea de crianças de 7 a 14 anos** com
  idade anotada, a faixa que falta no CHILDES-PT (77% dele é de 1 a 3 anos).

## Método

É o mesmo protocolo dos testes anteriores (`scripts/exploratorio/testar_fala_adulta_nova.py`,
`scripts/exploratorio/testar_olimpiada*.py`):

- TF-IDF com 50.000 features e n-gramas (1, 2), treinado com 4 algoritmos.
- Fontes novas normalizadas como o `text_model`, com 3 a 100 palavras.
- Treino e validação divididos 85/15 por falante ou texto, sem vazamento.
- Teto de 5.000 adultos por fonte nova no treino; os menores entram inteiros.
- Balanceamento 50/50 feito uma vez, antes do LOSO: o excesso de maiores sai dos adultos do B2W e o excesso
  de menores sai do Essay-BR (seed 42).
- Métrica: acurácia na fonte deixada fora do treino (leave-one-source-out). As tabelas mostram a
  **diferença para o treino atual**.

## Resultados

Diferença no LOSO para o treino atual, **média dos 4 algoritmos**. Positivo quer dizer que a fonte original
passou a ser mais reconhecida quando ficou fora do treino.

| Fonte adicionada | F1 val | **LOSO médio** | CHILDES | Essay-BR | Redações | B2W | C-ORAL | D&amp;G |
|---|---|---|---|---|---|---|---|---|
| +Olimpíada | −0,004 | **+0,148** | +0,179 | +0,544 | +0,247 | −0,042 | −0,024 | −0,013 |
| +SP2010 | −0,008 | +0,024 | −0,040 | −0,018 | −0,055 | +0,089 | +0,193 | −0,025 |
| +MuPe | −0,015 | +0,012 | −0,035 | −0,018 | −0,098 | +0,105 | +0,131 | −0,013 |
| +NURC-Recife | −0,016 | +0,026 | −0,060 | −0,036 | −0,028 | +0,108 | +0,188 | −0,015 |
| +PEUL-1980 | −0,048 | **+0,053** | +0,135 | +0,013 | +0,069 | +0,024 | +0,042 | +0,033 |
| +todas | −0,076 | +0,149 | +0,117 | +0,241 | +0,155 | +0,089 | +0,302 | −0,012 |

SVM linear, o melhor algoritmo em valores absolutos:

| Variante | F1 val | LOSO médio (6 originais) | LOSO da própria fonte |
|---|---|---|---|
| atual | 0,906 | 0,370 | — |
| +Olimpíada | 0,904 | 0,478 | 0,649 |
| +SP2010 | 0,897 | 0,395 | 0,602 |
| +MuPe | 0,891 | 0,384 | 0,539 |
| +NURC-Recife | 0,888 | 0,386 | 0,452 |
| +PEUL-1980 | 0,857 | 0,418 | 0,554 |
| +todas | 0,829 | 0,482 | 0,46–0,63 |

## Leitura, fonte por fonte

**Olimpíada: maior ganho.** A média do LOSO sobe +0,15. Ela ajuda as três fontes de menores: Essay-BR
(+0,54), Redações (+0,25) e CHILDES (+0,18). A perda é pequena nas fontes de adultos (B2W −0,04,
C-ORAL −0,02).

**PEUL-1980: a única que melhora todas as 6 fontes originais.** É o segundo maior ganho na média (+0,05). O
destaque é CHILDES (+0,14): é a primeira fonte testada que ajuda a fala infantil. Ela traz outra fonte de
fala de crianças, e com isso "fala" deixa de ser sinônimo de "CHILDES". Ajuda também C-ORAL (+0,04) e D&amp;G
(+0,03).

O custo é o F1 de validação (−0,05). Isso vem da própria validação do PEUL, onde menores e adultos estão no
mesmo gênero (entrevista). Nesse cenário o modelo não pode separar as classes pela fonte, o que torna o
PEUL a tarefa mais próxima da idade "de verdade". A queda de F1 aqui é um sinal honesto, não um defeito da
fonte.

**SP2010, MuPe e NURC-Recife: mesmo papel, com ganho parecido e redundante.** Cada uma sozinha sobe o C-ORAL
em +0,13 a +0,19 e o B2W em +0,09 a +0,11. Todas pioram CHILDES e as fontes escritas de menores: com mais
fala adulta no treino, a fala infantil passa a ser confundida com a de adultos. O ganho líquido é pequeno
(+0,01 a +0,03).

- **SP2010** tem o melhor saldo (+0,024): é a que menos prejudica e tem o maior LOSO próprio (0,60).
- **MuPe** tem o pior saldo (+0,012) e o maior prejuízo nas Redações (−0,10).

**Todas juntas:** a média (+0,149) fica praticamente igual à da Olimpíada sozinha (+0,148). O ganho só se
distribui melhor: C-ORAL sobe +0,30, B2W +0,09 e CHILDES +0,12. Em troca, o F1 de validação cai 0,08.

## Conjunto sugerido (`scripts/exploratorio/testar_conjunto_sugerido.py`)

Mesmo protocolo, com as combinações apontadas pelo teste fonte a fonte. O script leva cerca de 15 min.
Resultado: `outputs/results/cada_fonte_nova/conjunto_sugerido.{txt,csv}`.

Diferença no LOSO para o treino atual, média dos 4 algoritmos:

| Variante | F1 val | **LOSO médio** | CHILDES | Essay-BR | Redações | B2W | C-ORAL | D&amp;G |
|---|---|---|---|---|---|---|---|---|
| +Olimpíada + PEUL | −0,050 | **+0,184** | +0,280 | +0,522 | +0,267 | −0,001 | +0,017 | +0,017 |
| +Olimpíada + PEUL + SP2010 | −0,057 | +0,178 | +0,228 | +0,450 | +0,235 | +0,018 | +0,134 | +0,005 |
| +todas (referência) | −0,076 | +0,149 | +0,117 | +0,241 | +0,155 | +0,089 | +0,302 | −0,012 |

SVM linear: o LOSO médio fica em 0,508 com Olimpíada + PEUL e em 0,517 com + SP2010. O dataset atual tem 0,370
e a variante com todas, 0,482.

- **Olimpíada + PEUL tem o maior ganho médio de todas as variantes testadas (+0,18)**, acima de "todas as 5"
  (+0,15), com menos queda de F1.
- **CHILDES chega a +0,28**, o melhor resultado para a fala infantil em todos os testes.
- **Somar o SP2010 é uma troca:** o C-ORAL ganha (+0,02 → +0,13), CHILDES e Essay-BR perdem um pouco, e a
  média fica praticamente igual.

## Conclusão para a escolha de fontes

1. **Olimpíada** (Poema, Memórias e Crônica): entra com a melhor justificativa. A série é verificada e ela
   dá o maior ganho.
2. **PEUL-1980**: a melhor candidata para o lado infantil. É a única que melhora todas as fontes originais e
   a única que ajuda o CHILDES. A idade é exata e a faixa (7–14 anos) completa o CHILDES.
3. **Fala adulta**: as três fontes fazem a mesma coisa, então uma basta para tirar o C-ORAL do isolamento.
   Pelo saldo, **SP2010** é a preferível. MuPe e NURC-Recife acrescentam pouco e prejudicam as fontes de
   menores.

4. **Combinação:** a melhor é Olimpíada + PEUL (+0,18 na média do LOSO). Somar o SP2010 mantém a média e tira
   o C-ORAL do isolamento. É a opção mais equilibrada para ter mais de uma fonte em cada célula
   (classe × modalidade).

A decisão sobre o dataset oficial fica com Leonardo e o orientador.

## Gráficos

Gerados por `scripts/exploratorio/gerar_graficos.py` → `outputs/plots/fontes_novas/`:

- `01_ganho_perda_por_fonte.png`: heatmap de ganho (azul) e perda (vermelho) no LOSO de cada fonte original,
  por variante (média dos 4 algoritmos);
- `02_f1_vs_loso_svm.png`: F1 de validação × LOSO médio, por variante (SVM linear);
- `03_loso_por_fonte_svm.png`: LOSO absoluto de todas as fontes, originais e novas (SVM linear).

O teste da Olimpíada sem o Essay-BR está em `outputs/plots/olimpiada_sem_essay_br/loso_olimpiada_essay.png`.

## Variantes exportadas (para outros modelos)

`scripts/exploratorio/exportar_variantes_dataset.py` → `data/variantes/<variante>/{train,val,test}.csv`, com
`data/variantes/LEIAME.md` (composição por fonte e por split). São 9 variantes: `atual`, cada fonte sozinha,
`mais_olimpiada_peul`, `mais_olimpiada_peul_sp2010` e `mais_todas`. Juntas somam ~250 MB.

- As fontes originais usam o split oficial.
- As fontes novas ganham um teste (15%) separado por falante/texto. Por isso o treino delas é um pouco menor
  que nos testes em memória.
- Colunas: `text, text_model, underage, age, source`. Os atributos linguísticos das fontes novas ainda não
  foram calculados; isso só acontece se entrarem no build oficial.

## Reproduzir

```bash
python src/collection/collect_peul_censo1980.py   # baixa as transcrições públicas e gera data/processed/
python scripts/exploratorio/testar_cada_fonte_nova.py           # ~34 min em CPU
python scripts/exploratorio/testar_conjunto_sugerido.py         # ~15 min
python scripts/exploratorio/gerar_graficos.py                   # gráficos
python scripts/exploratorio/exportar_variantes_dataset.py       # data/variantes/
```
