# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<a href="https://www.fiap.com.br/">
  <img src="../../../assets/logo-fiap.png"
       alt="FIAP - Faculdade de Informática e Administração Paulista"
       width="40%">
</a>
</p>

<br>

# Da Terra ao Código: Automatizando a Classificação de Grãos com Machine Learning

## Grupo 14

## Integrantes

- RYAN PABLO CORREA DE PAULA - RM570587
- MATHEUS KAUÃ DA SILVA - RM569379

## Professores

### Tutor

- Thiago

### Coordenador

- FIAP

## Descrição

Esta atividade IR ALÉM aplica a metodologia CRISP-DM para desenvolver um modelo de aprendizado de máquina capaz de classificar variedades de grãos de trigo com base em características físicas medidas no Seeds Dataset, disponibilizado no UCI Machine Learning Repository.

O problema simula o contexto de cooperativas agrícolas de pequeno porte, nas quais a classificação manual de grãos pode ser lenta, custosa e sujeita a variações humanas. A solução automatiza a classificação entre as variedades Kama, Rosa e Canadian, comparando diferentes algoritmos supervisionados e otimizando seus hiperparâmetros.

## Metodologia CRISP-DM aplicada

1. Entendimento do negócio: automatizar a classificação de grãos e reduzir dependência de inspeção manual.
2. Entendimento dos dados: analisar 210 amostras com sete atributos físicos.
3. Preparação dos dados: tratar estrutura, validar ausências, padronizar variáveis e separar treino/teste.
4. Modelagem: treinar KNN, SVM, Random Forest, Naive Bayes e Regressão Logística.
5. Avaliação: comparar acurácia, precisão, recall, F1-score e matrizes de confusão.
6. Implantação: salvar notebook, métricas, gráficos, modelo final e relatório.

## Estrutura de pastas

- `Ir Além`: notebook principal da entrega.
- `data`: dataset bruto e dataset tratado.
- `src`: pipeline Python reproduzível.
- `reports`: métricas, gráficos e relatório técnico.
- `models`: modelo final salvo em `joblib`.
- `docs`: checklist e detalhes de execução.

## Como executar

Instale as dependências:

```bash
pip install -r requirements.txt
```

Execute o pipeline:

```bash
python src/seeds_pipeline.py
```

Gere o notebook com os resultados:

```bash
python scripts/build_notebook.py
```

Gere o relatório PDF:

```bash
python scripts/build_report_pdf.py
```

## Arquivos principais

- Notebook: `Ir Além/seeds_grain_classification_crispdm.ipynb`
- Relatório PDF: `reports/seeds_classification_report.pdf`
- Relatório Markdown: `docs/relatorio_tecnico.md`
- Visualização HTML do notebook: `reports/seeds_grain_classification_crispdm.html`
- Métricas dos modelos: `reports/model_metrics.csv`
- Modelo final: `models/best_seed_classifier.joblib`
- Dataset tratado: `data/seeds_clean.csv`

## Fonte do dataset

Seeds Dataset - UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/236/seeds

## Histórico de lançamentos

- 1.0.0 - 18/06/2026
  - Entrega completa da atividade IR ALÉM com notebook, pipeline, gráficos, métricas, otimização e relatório.
