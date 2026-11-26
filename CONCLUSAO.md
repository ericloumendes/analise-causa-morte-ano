# Conclusão (rascunho — revisar e completar após rodar a LLM)

## O que os dados mostram

1. **Três perfis de mortalidade** (k-means, k = 3, silhueta 0,24; confirmado pelo hierárquico Ward, ARI 0,73):
   - **Grupo 1 — "crônico"** (66 países em 2019): ~91% das mortes por doenças crônicas; câncer,
     demências e cardiovasculares acima da média (ex.: países da Europa, EUA, Japão, China em 2019).
   - **Grupo 2 — "em transição"** (70 países): ~72% crônicas, mas com mais causas externas (~10%):
     trânsito, afogamento, violência, além de diabetes e doença renal (ex.: Brasil, México, Índia, Egito).
   - **Grupo 3 — "infeccioso"** (39 países): ~60% das mortes por infecciosas, maternas, neonatais e
     nutricionais; malária, diarreia, meningite e tuberculose acima da média (África Subsaariana).
2. **Similaridade:** os vizinhos mais próximos são coerentes geograficamente e socioeconomicamente
   (Rússia ↔ Ucrânia/Belarus/Bálticos; África do Sul ↔ Eswatini/Botsuana/Namíbia; Brasil ↔ Paraguai/Panamá/Colômbia).
   A distância euclidiana e a de cosseno concordam (Spearman 0,87), então o resultado não depende da métrica.
3. **Outliers (2019):** dois tipos — (a) extremos do grupo infeccioso (Mali, Níger, Chade, Somália) e
   (b) países com uma causa específica muito acima do normal: conflitos (Afeganistão, Iêmen), violência
   (Guatemala, El Salvador), trânsito (Catar), doenças hepáticas (Egito), HIV (Moçambique).
4. **Evolução:** 47 de 175 países mudaram de grupo entre 1990 e 2019 e **todas** as mudanças foram na
   direção 3 → 2 ou 2 → 1 (nenhum país regrediu). A mediana da participação das doenças infecciosas/
   maternas/neonatais/nutricionais caiu de 25,6% para 9,2%, e a das crônicas subiu de 63,9% para 81,9%.
   É a transição epidemiológica aparecendo nos dados.

## Avaliação crítica da resposta da LLM

*(Preencher depois de ler `resultados/resposta_llm.md` e `resultados/verificacao_resposta_llm.json`.)*

1. A LLM descreveu corretamente os valores e padrões? —
2. Ela afirmou algo que não estava no resumo? (ver números/países sinalizados na verificação automática) —
3. A interpretação é coerente com o contexto do dataset? —
4. Existe outra explicação possível para o resultado? —
5. Qual conclusão eu sustento com os dados? —

## Limitações

- **Proporção ≠ risco:** a participação das crônicas sobe também porque as infecciosas caem; o
  dataset não traz população, então não é possível falar em taxa de mortalidade.
- Os dados são **estimativas de modelo** do GBD, não registros de óbito; em países com pouca
  informação as estimativas têm mais incerteza.
- A silhueta é modesta (0,24), e k = 2 teria silhueta maior: os grupos são faixas de um contínuo
  (PC1 explica 41%), não categorias bem separadas.
- Países pequenos (< 1.000 mortes/ano) foram excluídos; a conclusão não vale para eles.
- Comparar só 1990 e 2019 ignora eventos intermediários (ex.: genocídio de Ruanda em 1994).
