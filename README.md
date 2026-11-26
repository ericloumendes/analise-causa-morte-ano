# Perfis globais de mortalidade: similaridade e outliers entre países (1990–2019)

Projeto Final Individual — Mineração de Dados com apoio de LLM via API
Aluno: Eric Lourenço Mendes da Silva — 6º DSM

**Pergunta:** quais países apresentam perfis de mortalidade (proporção de mortes por causa) mais
semelhantes entre si, quais se afastam do comportamento geral (outliers) e como esses perfis evoluíram
entre 1990 e 2019?

## Como executar

Pré-requisito: [uv](https://docs.astral.sh/uv/). O dataset é público e é baixado automaticamente do
Kaggle pelo `kagglehub` (não precisa de login).

```bash
uv sync                      # cria o ambiente (Python 3.12) com pandas, orange3, kagglehub, anthropic...
cp .env.example .env         # coloque sua ANTHROPIC_API_KEY no .env
uv run main.py               # pipeline completo: dados -> mineração -> LLM -> verificação
uv run main.py --sem-llm     # só a mineração (o prompt é salvo, a API não é chamada)
```

## Estrutura

| Arquivo | Etapa |
| --- | --- |
| [main.py](main.py) | Orquestra o pipeline e imprime cada etapa |
| [projeto/config.py](projeto/config.py) | Parâmetros, limiares e tradução/agrupamento das causas |
| [projeto/dados.py](projeto/dados.py) | 1. Download do CSV via Kaggle (`kagglehub`) |
| [projeto/preparacao.py](projeto/preparacao.py) | 2–3. Entendimento, qualidade, engenharia e seleção de atributos, padronização (Orange) |
| [projeto/mineracao.py](projeto/mineracao.py) | 4. Similaridade/distância, outliers, agrupamento, PCA, evolução (Orange) |
| [projeto/resumo.py](projeto/resumo.py) | 5. Tabelas CSV + resumo estruturado (JSON) enviado à LLM |
| [projeto/graficos.py](projeto/graficos.py) | Gráficos em `resultados/graficos/` |
| [projeto/llm.py](projeto/llm.py) | 6. Prompt, chamada à API do Claude e verificação automática da resposta |
| [CONCLUSAO.md](CONCLUSAO.md) | 7. Conclusão crítica |

## Dataset

- **Fonte:** [Kaggle — World Deaths and Causes (1990–2019)](https://www.kaggle.com/datasets/madhurpant/world-deaths-and-causes-1990-2019),
  originalmente Our World in Data / IHME (Global Burden of Disease 2019).
- **Arquivo:** `annual_deaths_by_causes.csv` — 7.273 linhas × 35 colunas (país, código ISO, ano e 32 causas).
  Cada linha = número de mortes por causa em um país/região em um ano.
- **Privacidade:** somente totais agregados por país e ano; nenhum dado pessoal. A LLM recebe apenas
  estatísticas agregadas (perfis de grupos, outliers, variações).

## Decisões de preparação (e justificativas)

| Decisão | Justificativa |
| --- | --- |
| Remover 49 agregados (regiões, OMS, Banco Mundial, "World", URSS, Iugoslávia…) | Sem código ISO ou com código `OWID_*`: não são países e duplicariam mortes |
| Remover 8 territórios com série incompleta | Não têm os 30 anos ou têm causas ausentes (são os ~6% de ausentes) |
| Remover coluna `terrorism` | 60% ausente; vem de outra fonte (GTD) e já está contida em "conflitos e terrorismo" |
| Remover `protein_energy_malnutrition` | Subcategoria de "deficiências nutricionais" (r = 0,997): contaria as mesmas mortes duas vezes |
| Remover 29 países com < 1.000 mortes/ano | Proporções instáveis: em Tokelau (9 mortes/ano) 1 morte = 11% do total; na 1ª execução eles dominavam a lista de outliers |
| **Engenharia de atributos:** proporção de cada causa no total de mortes | Elimina o efeito do tamanho da população; compara a *composição* das mortes |
| Agrupar causas em crônicas / infecciosas-maternas-neonatais-nutricionais / externas | Nível 1 da classificação do GBD; usado para descrever os grupos |
| **Seleção:** descartar causas com participação média < 0,2% | Uso de drogas, desastres naturais, calor/frio, envenenamentos e hepatite aguda: pouco informativas e, no caso de desastres, dominadas por eventos pontuais |
| **Seleção:** descartar uma causa de cada par com \|r\| > 0,9 | Parkinson (r = 0,92 com Alzheimer) — redundante |
| **Transformação:** raiz quadrada + z-score (`Orange.preprocess.Normalize`) | As proporções são muito assimétricas (malária tem mediana 0% e máximo 25%); a raiz reduz a assimetria (ex.: conflitos 8,2 → 4,4) e o z-score faz cada causa pesar igual na distância |

Resultado: **175 países × 24 causas**, nos anos 1990 e 2019 (350 perfis).

## Técnicas de mineração (Orange 3)

- **Similaridade e distância:** `Orange.distance.Euclidean` e `Cosine`; k = 5 vizinhos mais próximos.
  As duas métricas concordam bem (Spearman 0,87; 80% de sobreposição dos 5-NN).
- **Outliers:** z-score por causa (|z| > 3), IQR por causa, distância ao perfil médio global e
  `Orange.classification.IsolationForestLearner` (8 de 9 detectados pelo Isolation Forest estão no top 12 por distância).
- **Agrupamento:** `Orange.clustering.KMeans` com k escolhido pela silhueta (k = 3); conferido com
  agrupamento hierárquico Ward (`Orange.clustering.hierarchical`), ARI = 0,73.
  Os perfis de 1990 e 2019 são agrupados juntos para que os grupos sejam comparáveis entre os anos.
- **PCA** (`Orange.projection.PCA`) para visualização: PC1 (41%) opõe crônicas × infecciosas/maternas/neonatais.

O arquivo `resultados/dados_padronizados_1990_2019.tab` pode ser aberto diretamente no Orange Canvas.

## Saídas (`resultados/`)

- `resumo_para_llm.json` — tudo o que a LLM recebe
- `prompt_llm.txt` / `resposta_llm.md` / `verificacao_resposta_llm.json` — integração com a LLM
- `grupos_por_pais_ano.csv`, `transicoes_grupos_1990_2019.csv`, `vizinhos_mais_proximos_2019.csv`,
  `matriz_distancia_euclidiana_2019.csv`, `distancia_ao_perfil_medio_2019.csv`,
  `valores_extremos_zscore_2019.csv`, `deslocamento_1990_2019.csv`, `proporcoes_por_causa.csv`
- `relatorio_preparacao.json` — tudo o que foi removido e por quê
- `graficos/` — silhueta, PCA 2019, trajetórias 1990→2019, heatmap dos grupos, outliers, transição epidemiológica

## Integração com a LLM

- **Modelo:** Claude (`claude-opus-5-5`) via SDK oficial `anthropic`, chave lida de `ANTHROPIC_API_KEY` (`.env`).
- **Entrada:** somente o resumo agregado em JSON (~20 mil caracteres), nunca o CSV.
- **Prompt** (ver [projeto/llm.py](projeto/llm.py)): contexto dos dados; limites (usar só os números
  fornecidos, marcar conhecimento externo como "(hipótese)", lembrar que proporção ≠ risco);
  formato de saída em 7 seções.
- **Verificação automática:** após a resposta, o código lista números e países citados pela LLM que
  **não** estão no resumo (possíveis invenções) e conta as marcações de hipótese.

## Diferenças em relação à proposta (Entrega 1)

- O CSV disponível no Kaggle tem 35 colunas (não há coluna de execuções); a coluna muito ausente é `terrorism`.
- Incluído o filtro de países com poucas mortes e a transformação raiz quadrada, ambos motivados pelos dados.
