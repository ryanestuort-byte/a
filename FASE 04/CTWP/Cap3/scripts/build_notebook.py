from __future__ import annotations

import json
import textwrap
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "Ir Além" / "seeds_grain_classification_crispdm.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def main() -> None:
    summary = json.loads((PROJECT_ROOT / "reports" / "summary.json").read_text(encoding="utf-8"))
    best_model = summary["best_model"]
    top_features = summary["top_features_random_forest"]
    top_features_text = ", ".join(item["feature"] for item in top_features)

    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    }

    nb.cells = [
        md(
            """
            # Da Terra ao Código: Automatizando a Classificação de Grãos com Machine Learning

            **Atividade IR ALÉM - Fase 04 / CTWP / Cap3**

            **Integrantes**

            - RYAN PABLO CORREA DE PAULA - RM570587
            - MATHEUS KAUÃ DA SILVA - RM569379

            **Dataset:** Seeds Dataset - UCI Machine Learning Repository  
            **Fonte:** https://archive.ics.uci.edu/dataset/236/seeds
            """
        ),
        md(
            """
            ## 1. Entendimento do negócio

            Cooperativas agrícolas de pequeno porte podem depender de especialistas para classificar grãos manualmente. Esse processo exige tempo, pode variar conforme a experiência do avaliador e dificulta a padronização.

            O objetivo deste notebook é aplicar a metodologia **CRISP-DM** para construir e comparar modelos de Machine Learning que classifiquem grãos de trigo nas variedades **Kama**, **Rosa** e **Canadian** com base em características físicas.
            """
        ),
        md(
            """
            ## 2. Entendimento dos dados

            O Seeds Dataset possui 210 amostras, sete atributos numéricos e três classes balanceadas. Os atributos são:

            - área;
            - perímetro;
            - compacidade;
            - comprimento do núcleo;
            - largura do núcleo;
            - coeficiente de assimetria;
            - comprimento do sulco do núcleo.
            """
        ),
        code(
            """
            from pathlib import Path
            import json
            import pandas as pd
            import matplotlib.pyplot as plt
            from IPython.display import Image, display

            current = Path.cwd()
            PROJECT_ROOT = current if (current / "data").exists() else current.parent
            DATA_DIR = PROJECT_ROOT / "data"
            REPORTS_DIR = PROJECT_ROOT / "reports"
            FIGURES_DIR = REPORTS_DIR / "figures"

            data = pd.read_csv(DATA_DIR / "seeds_clean.csv")
            summary = json.loads((REPORTS_DIR / "summary.json").read_text(encoding="utf-8"))

            data.head()
            """
        ),
        code(
            """
            print(f"Dimensões do dataset: {data.shape[0]} linhas x {data.shape[1]} colunas")
            data["variety"].value_counts()
            """
        ),
        md(
            """
            ## 3. Estatísticas descritivas

            A tabela abaixo apresenta média, mediana, desvio padrão, mínimo e máximo de cada característica física.
            """
        ),
        code(
            """
            descriptive = pd.read_csv(REPORTS_DIR / "descriptive_statistics.csv", index_col=0)
            descriptive
            """
        ),
        md(
            """
            ## 4. Valores ausentes

            O enunciado pede a identificação e tratamento de valores ausentes. O dataset original da UCI não possui valores faltantes, o que foi confirmado abaixo.
            """
        ),
        code(
            """
            missing = data.isna().sum().to_frame("valores_ausentes")
            missing
            """
        ),
        md(
            """
            ## 5. Visualização exploratória

            Os histogramas mostram a distribuição das variáveis por variedade de trigo.
            """
        ),
        code(
            """
            display(Image(filename=str(FIGURES_DIR / "histograms.png")))
            """
        ),
        md("Os boxplots ajudam a comparar dispersão, mediana e possíveis valores extremos entre as classes."),
        code(
            """
            display(Image(filename=str(FIGURES_DIR / "boxplots.png")))
            """
        ),
        md(
            """
            O mapa de correlação mostra forte relação entre medidas geométricas como área, perímetro, comprimento e largura. Isso é esperado porque grãos maiores tendem a apresentar várias medidas físicas maiores ao mesmo tempo.
            """
        ),
        code(
            """
            display(Image(filename=str(FIGURES_DIR / "correlation_heatmap.png")))
            """
        ),
        md(
            """
            Os gráficos de dispersão indicam que existe separação visual razoável entre variedades quando combinamos medidas como área, comprimento, largura e sulco do núcleo.
            """
        ),
        code(
            """
            display(Image(filename=str(FIGURES_DIR / "scatter_pairplot.png")))
            """
        ),
        md(
            """
            ## 6. Preparação dos dados

            A separação treino/teste foi feita com 70% dos dados para treinamento e 30% para teste. A divisão foi estratificada para manter a proporção das três variedades.

            A padronização foi aplicada aos algoritmos sensíveis à escala, como KNN, SVM e Regressão Logística, usando `StandardScaler` dentro de `Pipeline`. Isso evita vazamento de dados, pois o scaler aprende apenas no treino.
            """
        ),
        code(
            """
            baseline_metrics = pd.read_csv(REPORTS_DIR / "model_metrics.csv")
            optimized_metrics = pd.read_csv(REPORTS_DIR / "optimized_model_metrics.csv")

            baseline_metrics
            """
        ),
        md(
            """
            ## 7. Modelagem baseline

            Foram comparados cinco algoritmos:

            - K-Nearest Neighbors;
            - Support Vector Machine;
            - Random Forest;
            - Gaussian Naive Bayes;
            - Logistic Regression.

            A comparação foi feita com acurácia, precisão macro, recall macro e F1 macro.
            """
        ),
        code(
            """
            baseline_metrics.sort_values("f1_macro", ascending=False)
            """
        ),
        md(
            """
            ## 8. Otimização com Grid Search

            Após a avaliação inicial, foi aplicado `GridSearchCV` com validação cruzada estratificada e métrica `f1_macro`. A escolha de `f1_macro` evita favorecer uma classe específica, mesmo que o conjunto seja balanceado.
            """
        ),
        code(
            """
            optimized_metrics.sort_values("f1_macro", ascending=False)
            """
        ),
        code(
            """
            best_params = json.loads((REPORTS_DIR / "best_params.json").read_text(encoding="utf-8"))
            best_params
            """
        ),
        md(
            f"""
            ## 9. Melhor modelo

            O melhor modelo final foi **{best_model["name"]}**, com:

            - acurácia: **{best_model["accuracy"]:.4f}**;
            - precisão macro: **{best_model["precision_macro"]:.4f}**;
            - recall macro: **{best_model["recall_macro"]:.4f}**;
            - F1 macro: **{best_model["f1_macro"]:.4f}**.
            """
        ),
        code(
            """
            display(Image(filename=str(FIGURES_DIR / "model_comparison_f1.png")))
            """
        ),
        md(
            """
            ## 10. Matrizes de confusão

            As matrizes de confusão mostram onde os modelos acertaram e erraram no conjunto de teste.
            """
        ),
        code(
            """
            for image_path in sorted(FIGURES_DIR.glob("confusion_matrix_*_optimized.png")):
                print(image_path.name)
                display(Image(filename=str(image_path)))
            """
        ),
        md(
            f"""
            ## 11. Interpretação e insights

            O Random Forest permite avaliar importância de variáveis. As três características mais relevantes para esse modelo foram: **{top_features_text}**.

            No contexto agrícola, isso indica que a classificação pode ser automatizada com bons resultados usando medições físicas simples do grão. A análise mostra que medidas geométricas capturam diferenças reais entre as variedades, reduzindo dependência de classificação visual manual.
            """
        ),
        code(
            """
            feature_importance = pd.read_csv(REPORTS_DIR / "feature_importance_random_forest.csv")
            feature_importance
            """
        ),
        code(
            """
            display(Image(filename=str(FIGURES_DIR / "feature_importance_random_forest.png")))
            """
        ),
        md(
            """
            ## 12. Conclusão

            A atividade atende às etapas solicitadas:

            - análise e pré-processamento dos dados;
            - estatísticas descritivas;
            - histogramas, boxplots, correlações e dispersões;
            - tratamento/validação de ausentes;
            - padronização das características;
            - comparação de múltiplos algoritmos;
            - otimização via Grid Search;
            - avaliação com acurácia, precisão, recall, F1-score e matrizes de confusão;
            - interpretação dos resultados no contexto da classificação de grãos.

            O modelo final salvo em `models/best_seed_classifier.joblib` pode ser usado como base para uma aplicação de classificação automática em cooperativas agrícolas.
            """
        ),
    ]

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Notebook gerado em {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
