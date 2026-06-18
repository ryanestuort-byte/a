# Decisões técnicas

## Dataset

Foi utilizado o Seeds Dataset da UCI Machine Learning Repository. O conjunto possui 210 amostras e três classes de trigo: Kama, Rosa e Canadian.

## Pré-processamento

As variáveis são numéricas contínuas e apresentam escalas diferentes. Por isso, os modelos sensíveis a distância ou margem, como KNN, SVM e Regressão Logística, foram treinados com `StandardScaler`.

## Algoritmos comparados

Foram comparados cinco classificadores:

- K-Nearest Neighbors;
- Support Vector Machine;
- Random Forest;
- Gaussian Naive Bayes;
- Logistic Regression.

## Otimização

Foi usado `GridSearchCV` com validação cruzada estratificada para buscar melhores hiperparâmetros. A métrica de otimização escolhida foi `f1_macro`, pois trata as três classes com o mesmo peso.

## Avaliação

A avaliação usou:

- acurácia;
- precisão macro;
- recall macro;
- F1 macro;
- matriz de confusão;
- relatório de classificação por classe.

## Interpretação

Além das métricas, o projeto analisa importância de variáveis do Random Forest, correlações e dispersões entre medidas físicas do grão. Isso permite relacionar o desempenho dos modelos ao contexto real da classificação agrícola.
