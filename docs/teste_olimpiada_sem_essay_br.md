# Teste: Olimpíada de Língua Portuguesa no lugar do Essay-BR

**Teste exploratório, feito em 24/09/2026. O dataset oficial não foi alterado:** as variantes são montadas em
memória pelo script, e `configs/config.yaml`, `build_and_explore.py` e `data/final/` continuam como estavam.

- Script: `scripts/exploratorio/testar_olimpiada_sem_essay_br.py`
- Resultado: `outputs/results/olimpiada/olimpiada_sem_essay_br.{txt,csv}` (git-ignored; regenerar com o script)
- Coletor: `src/collection/collect_olimpiada.py` → `data/processed/olimpiada.csv` (engatilhado, fora do build)

## Pergunta

O rótulo "menor" do Essay-BR é presumido: não há idade nem série por redação. A Olimpíada traz escrita de
alunos de escola pública com a série conhecida. Com ela, o Essay-BR ainda é necessário? E a Olimpíada funciona
usando só as categorias com referência de idade segura?

## Referência de idade da Olimpíada

A fonte **não tem idade por aluno**. A série vem da categoria do concurso, que só aceita alunos de certas
séries. As séries por categoria estão escritas na apresentação de cada coletânea em PDF:

| Edição | Poema | Memórias literárias | Crônica | Artigo de opinião | Fonte da informação |
|---|---|---|---|---|---|
| 2008 | 4ª–5ª série (5º–6º ano) | 7ª–8ª série (8º–9º ano) | não houve | 2º–3º EM | apresentação da coletânea |
| 2010–2016 | 5º–6º EF | 7º–8º EF | 9º EF–1º EM | 2º–3º EM | apresentação da coletânea |
| 2019 | 5º EF | 6º–7º EF | 8º–9º EF | 3º EM | regulamento da edição (**não está no PDF; falta citar**) |

- A apresentação de 2008 lista só as séries atendidas, não a série de cada categoria. A atribuição por
  categoria segue a das edições seguintes.
- Pela idade prevista na LDB (ensino fundamental de 9 anos), Poema, Memórias e Crônica vão de ~10 a ~16 anos.
  Mesmo com 2 anos de distorção idade-série, que é indicador oficial do INEP, ficam abaixo de 18.
- **Artigo de opinião (2º–3º EM) fica de fora**: ali pode haver alunos com 18 anos ou mais. São 4.165 das
  18.323 unidades.

## Correções no coletor feitas antes do teste

1. **2008 estava rotulado inteiro como Memórias.** O PDF junta três livros: Memórias (pp. 3–100), Artigo de
   opinião (pp. 103–140) e Poesia (pp. 143 em diante). Isso deixava 608 unidades de Artigo passarem como
   texto do ensino fundamental. O coletor agora separa por faixa de páginas.
2. **A série de Memórias em 2008 estava errada**: o coletor dizia 6ª–7ª série, o PDF diz 7ª–8ª.
3. **Páginas de sumário e listas de nomes entravam como texto de aluno** (2008 e 2014). O novo filtro descarta
   23 páginas; conferi uma a uma e todas são sumário ou lista de nomes.

Resultado: 18.323 unidades (antes 18.791). Das que entram no teste, 13.095 vão para o treino e 1.062 para a
validação. Os testes anteriores (`scripts/exploratorio/testar_olimpiada.py`) usaram a versão antiga do arquivo, com
Artigo e sumários.

## Método

Mesmo protocolo de `scripts/exploratorio/testar_olimpiada.py` e
`scripts/exploratorio/testar_fala_adulta_nova.py`:

- **Representação:** TF-IDF com 50.000 features e n-gramas (1, 2), com os 4 algoritmos (Naive Bayes, Regressão
  Logística, SVM linear e Random Forest).
- **Fontes novas:** entram só em memória, com a mesma normalização do `text_model`, de 3 a 100 palavras.
  Treino e validação são divididos 85/15 por grupo, sem vazamento, e cada fonte nova tem teto de 5.000 adultos
  no treino.
- **Balanceamento 50/50**, feito uma vez antes do LOSO. Excesso de menores é cortado do Essay-BR; excesso de
  maiores, dos adultos do B2W (seed 42).
- **Métrica por fonte:** acurácia na fonte que ficou fora do treino (leave-one-source-out). Quando o Essay-BR
  não está no treino, a acurácia nele é a do modelo completo, porque ele também é uma fonte nunca vista. Assim
  a média das 6 fontes originais continua comparável entre as variantes.

### Variantes

| Variante | Treino |
|---|---|
| atual | dataset oficial |
| +Olimpíada | + Olimpíada; Essay-BR cortado de 20.664 para 7.569 para manter 50/50 |
| +Olimpíada −Essay-BR | sem Essay-BR; adultos do B2W cortados de 25.198 para 17.629 |
| +Olimpíada −Essay-BR +fala adulta | idem, + SP2010, MuPe e NURC-Recife (5.000 adultos cada); B2W cortado para 4.235 |

## Resultados

SVM linear, o melhor algoritmo na média do LOSO:

| Métrica | atual | +Olimpíada | +Olimp. −Essay-BR | +Olimp. −Essay-BR +fala adulta |
|---|---|---|---|---|
| F1 na validação | 0,906 | 0,904 | 0,884 | 0,831 |
| **LOSO, média das 6 originais** | **0,370** | **0,478** | **0,505** | **0,530** |
| CHILDES-PT | 0,298 | 0,439 | 0,428 | 0,277 |
| Essay-BR | 0,093 | 0,518 | 0,555* | 0,306* |
| Redações do 5º ano | 0,706 | 0,851 | 0,851 | 0,827 |
| B2W-Reviews | 0,416 | 0,406 | 0,519 | 0,693 |
| C-ORAL-BRASIL | 0,152 | 0,129 | 0,144 | 0,535 |
| Discurso & Gramática | 0,556 | 0,522 | 0,537 | 0,540 |
| **Olimpíada** | — | **0,649** | **0,434** | **0,218** |

\* Essay-BR fora do treino: acurácia do modelo completo.

Média do LOSO nas 6 originais, nos outros algoritmos (mesma ordem de variantes):

| Algoritmo | atual | +Olimp. | −Essay-BR | +fala adulta |
|---|---|---|---|---|
| Naive Bayes | 0,237 | 0,402 | 0,446 | 0,479 |
| Regressão Logística | 0,302 | 0,439 | 0,470 | 0,500 |
| Random Forest | 0,229 | 0,412 | 0,423 | 0,472 |

## Leitura

1. **A Olimpíada ajuda mesmo sem o Artigo de opinião.** Com o SVM, a média do LOSO sobe de 0,37 para 0,48.
   CHILDES-PT (0,30 → 0,44) e Redações do 5º ano (0,71 → 0,85) melhoram, não só o Essay-BR.
2. **A média sobe quando o Essay-BR sai, mas esconde uma perda.** Sem o Essay-BR, a Olimpíada vira a única
   fonte de escrita de adolescentes, e o LOSO dela cai de 0,65 para 0,43 (0,22 com a fala adulta). É o mesmo
   problema que o Essay-BR tinha no dataset atual: uma célula "escrita × menor adolescente" com uma fonte só
   não generaliza. O ganho na média vem quase todo do B2W (0,41 → 0,69), porque o modelo deixa de associar
   escrita a menor.
3. **O gênero textual pesa.** No teste anterior, com o Artigo de opinião, o LOSO do Essay-BR foi 0,88; sem o
   Artigo, é 0,52. O Artigo é argumentativo, como as redações do ENEM do Essay-BR. De novo, o LOSO mede em
   boa parte o salto entre gêneros, não só entre idades.
4. **A fala adulta ajuda o C-ORAL (0,14 → 0,54) e o B2W, mas piora CHILDES e Olimpíada.** A classe "maior"
   passa a ter muita fala, e a fala infantil (CHILDES) perde a exclusividade da modalidade oral.

## Conclusão

Os números **não sustentam extinguir o Essay-BR** só com a Olimpíada (Poema, Memórias e Crônica). As duas
fontes se sustentam uma à outra na escrita de adolescentes: tirando uma, a outra deixa de ser reconhecida.
Alternativas para discutir com o orientador:

- **(a)** manter o Essay-BR reduzido (~7,5 mil) junto com a Olimpíada, documentando que o rótulo dele é
  presumido;
- **(b)** incluir o Artigo de opinião da Olimpíada, justificando o risco de alunos com 18 anos ou mais (em 2019,
  só 3º EM), para ter uma segunda fonte argumentativa;
- **(c)** buscar outra fonte de escrita de adolescentes com série ou idade verificada.

A decisão sobre o dataset oficial fica com Leonardo e o orientador.

## Reproduzir

```bash
python src/collection/collect_olimpiada.py         # regenera data/processed/olimpiada.csv
python scripts/exploratorio/testar_olimpiada_sem_essay_br.py    # ~14 min em CPU
```
