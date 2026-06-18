# Relatório técnico - Classificação de grãos de trigo

## Identificação

**Atividade:** IR ALÉM - Da Terra ao Código: Automatizando a Classificação de Grãos com Machine Learning  
**Estrutura:** FASE 04 / CTWP / Cap3  
**Integrantes:** RYAN PABLO CORREA DE PAULA - RM570587; MATHEUS KAUÃ DA SILVA - RM569379

## Dataset

Foi utilizado o Seeds Dataset, da UCI Machine Learning Repository. O conjunto possui 210 amostras de grãos de trigo, com três variedades:

- Kama;
- Rosa;
- Canadian.

Cada variedade possui 70 amostras, portanto o dataset é balanceado.

## Características analisadas

- Área;
- Perímetro;
- Compacidade;
- Comprimento do núcleo;
- Largura do núcleo;
- Coeficiente de assimetria;
- Comprimento do sulco do núcleo.

## Pré-processamento

Não foram encontrados valores ausentes. As variáveis são numéricas contínuas, mas possuem escalas diferentes. Por esse motivo, a padronização com `StandardScaler` foi aplicada aos modelos sensíveis à escala.

A divisão treino/teste foi feita com:

- 70% para treinamento;
- 30% para teste;
- estratificação por classe.

## Modelos avaliados

Foram comparados cinco classificadores:

- KNN;
- SVM;
- Random Forest;
- Naive Bayes;
- Logistic Regression.

## Resultado otimizado

| Modelo | Acurácia | Precisão macro | Recall macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.9048 | 0.9112 | 0.9048 | 0.9025 |
| Logistic Regression | 0.8889 | 0.8899 | 0.8889 | 0.8884 |
| KNN | 0.8889 | 0.8880 | 0.8889 | 0.8881 |
| SVM | 0.8571 | 0.8555 | 0.8571 | 0.8540 |
| Naive Bayes | 0.8254 | 0.8339 | 0.8254 | 0.8251 |

O melhor modelo foi o **Random Forest**, com F1 macro de aproximadamente **0.9025**.

## Insights

As variáveis geométricas apresentam correlações relevantes. Área, perímetro, comprimento e largura do núcleo ajudam a separar as variedades porque representam diferenças físicas reais entre os grãos.

Modelos como KNN, SVM e Regressão Logística dependem bastante da escala das variáveis, por isso a padronização foi importante. O Random Forest teve melhor desempenho geral e também permite interpretar a importância das características.

## Conclusão

A solução mostra que é possível automatizar a classificação de grãos de trigo com aprendizado de máquina supervisionado. Em uma cooperativa agrícola, esse tipo de modelo pode reduzir tempo de triagem, padronizar decisões e apoiar especialistas no processo de classificação.
