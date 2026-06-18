from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"
RAW_DATA_PATH = DATA_DIR / "seeds_dataset.txt"
CLEAN_DATA_PATH = DATA_DIR / "seeds_clean.csv"
METRICS_PATH = REPORTS_DIR / "model_metrics.csv"
OPTIMIZED_METRICS_PATH = REPORTS_DIR / "optimized_model_metrics.csv"
SUMMARY_PATH = REPORTS_DIR / "summary.json"
BEST_MODEL_PATH = MODELS_DIR / "best_seed_classifier.joblib"

RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "area",
    "perimeter",
    "compactness",
    "kernel_length",
    "kernel_width",
    "asymmetry_coefficient",
    "kernel_groove_length",
]
TARGET_COLUMN = "class_id"
CLASS_NAMES = {
    1: "Kama",
    2: "Rosa",
    3: "Canadian",
}
FEATURE_LABELS = {
    "area": "Área",
    "perimeter": "Perímetro",
    "compactness": "Compacidade",
    "kernel_length": "Comprimento do núcleo",
    "kernel_width": "Largura do núcleo",
    "asymmetry_coefficient": "Coeficiente de assimetria",
    "kernel_groove_length": "Comprimento do sulco",
}


def ensure_dirs() -> None:
    for directory in [DATA_DIR, REPORTS_DIR, FIGURES_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def download_dataset() -> None:
    if RAW_DATA_PATH.exists() and RAW_DATA_PATH.stat().st_size > 0:
        return
    urllib.request.urlretrieve(DATA_URL, RAW_DATA_PATH)


def load_dataset() -> pd.DataFrame:
    download_dataset()
    data = pd.read_csv(
        RAW_DATA_PATH,
        sep=r"\s+",
        header=None,
        names=FEATURE_COLUMNS + [TARGET_COLUMN],
        engine="python",
    )
    data["variety"] = data[TARGET_COLUMN].map(CLASS_NAMES)
    data.to_csv(CLEAN_DATA_PATH, index=False)
    return data


def descriptive_statistics(data: pd.DataFrame) -> pd.DataFrame:
    stats = data[FEATURE_COLUMNS].agg(["mean", "median", "std", "min", "max"]).T
    stats = stats.rename(columns={"mean": "media", "median": "mediana", "std": "desvio_padrao"})
    stats.to_csv(REPORTS_DIR / "descriptive_statistics.csv")
    return stats


def plot_eda(data: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", palette="Set2")

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for index, feature in enumerate(FEATURE_COLUMNS):
        sns.histplot(data=data, x=feature, hue="variety", kde=True, ax=axes[index])
        axes[index].set_title(FEATURE_LABELS[feature])
        axes[index].set_xlabel("")
    for index in range(len(FEATURE_COLUMNS), len(axes)):
        axes[index].axis("off")
    fig.suptitle("Distribuição das características por variedade", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "histograms.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for index, feature in enumerate(FEATURE_COLUMNS):
        sns.boxplot(data=data, x="variety", y=feature, ax=axes[index])
        axes[index].set_title(FEATURE_LABELS[feature])
        axes[index].set_xlabel("")
    for index in range(len(FEATURE_COLUMNS), len(axes)):
        axes[index].axis("off")
    fig.suptitle("Boxplots por variedade de trigo", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "boxplots.png", dpi=180)
    plt.close(fig)

    corr = data[FEATURE_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="BrBG", center=0, linewidths=0.4, ax=ax)
    ax.set_title("Correlação entre características físicas dos grãos")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=180)
    plt.close(fig)

    pair_features = ["area", "perimeter", "kernel_length", "kernel_width", "kernel_groove_length"]
    pair = sns.pairplot(data[pair_features + ["variety"]], hue="variety", corner=True, diag_kind="hist")
    pair.fig.suptitle("Relações entre características selecionadas", y=1.02, fontsize=14, fontweight="bold")
    pair.savefig(FIGURES_DIR / "scatter_pairplot.png", dpi=180)
    plt.close(pair.fig)


def split_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    return train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_models() -> dict[str, Pipeline]:
    numeric_features = FEATURE_COLUMNS
    scaler = ColumnTransformer(
        transformers=[("numeric", StandardScaler(), numeric_features)],
        remainder="drop",
    )
    return {
        "KNN": Pipeline([("scaler", scaler), ("model", KNeighborsClassifier())]),
        "SVM": Pipeline([("scaler", scaler), ("model", SVC(random_state=RANDOM_STATE))]),
        "Random Forest": Pipeline(
            [("model", RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=200))]
        ),
        "Naive Bayes": Pipeline([("scaler", scaler), ("model", GaussianNB())]),
        "Logistic Regression": Pipeline(
            [
                ("scaler", scaler),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, optimized: bool) -> dict[str, object]:
    predictions = model.predict(x_test)
    metrics = {
        "modelo": name,
        "otimizado": optimized,
        "acuracia": accuracy_score(y_test, predictions),
        "precisao_macro": precision_score(y_test, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
    }

    suffix = "optimized" if optimized else "baseline"
    report = classification_report(
        y_test,
        predictions,
        target_names=[CLASS_NAMES[class_id] for class_id in sorted(CLASS_NAMES)],
        output_dict=True,
        zero_division=0,
    )
    (REPORTS_DIR / f"classification_report_{name.lower().replace(' ', '_')}_{suffix}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    cm = confusion_matrix(y_test, predictions, labels=sorted(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=[CLASS_NAMES[class_id] for class_id in sorted(CLASS_NAMES)]).plot(
        cmap="YlGnBu",
        values_format="d",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Matriz de confusão - {name} ({'otimizado' if optimized else 'baseline'})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}_{suffix}.png", dpi=180)
    plt.close(fig)

    return metrics


def baseline_training(
    models: dict[str, Pipeline],
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    trained_models = {}
    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        trained_models[name] = model
        rows.append(evaluate_model(name, model, x_test, y_test, optimized=False))
    metrics = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    metrics.to_csv(METRICS_PATH, index=False)
    return metrics, trained_models


def parameter_grids() -> dict[str, dict[str, list[object]]]:
    return {
        "KNN": {
            "model__n_neighbors": [3, 5, 7, 9, 11],
            "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"],
        },
        "SVM": {
            "model__C": [0.1, 1, 5, 10, 50],
            "model__kernel": ["linear", "rbf"],
            "model__gamma": ["scale", "auto", 0.01, 0.1],
        },
        "Random Forest": {
            "model__n_estimators": [100, 200, 350],
            "model__max_depth": [None, 3, 5, 8],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "Naive Bayes": {
            "model__var_smoothing": np.logspace(-10, -7, 4).tolist(),
        },
        "Logistic Regression": {
            "model__C": [0.05, 0.1, 1, 5, 10],
            "model__solver": ["lbfgs", "newton-cg"],
        },
    }


def optimize_models(
    models: dict[str, Pipeline],
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, dict[str, object]]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grids = parameter_grids()
    rows = []
    optimized_models = {}
    best_params = {}

    for name, model in models.items():
        search = GridSearchCV(
            estimator=model,
            param_grid=grids[name],
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(x_train, y_train)
        best_model = search.best_estimator_
        optimized_models[name] = best_model
        best_params[name] = {
            "best_params": search.best_params_,
            "best_cv_f1_macro": float(search.best_score_),
        }
        rows.append(evaluate_model(name, best_model, x_test, y_test, optimized=True))

    metrics = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    metrics.to_csv(OPTIMIZED_METRICS_PATH, index=False)
    (REPORTS_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics, optimized_models, best_params


def plot_model_comparison(baseline: pd.DataFrame, optimized: pd.DataFrame) -> None:
    combined = pd.concat([baseline, optimized], ignore_index=True)
    combined["versao"] = combined["otimizado"].map({False: "Baseline", True: "Otimizado"})
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=combined, x="modelo", y="f1_macro", hue="versao", ax=ax)
    ax.set_ylim(0.80, 1.01)
    ax.set_title("Comparação de desempenho dos classificadores")
    ax.set_xlabel("Modelo")
    ax.set_ylabel("F1 macro")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_f1.png", dpi=180)
    plt.close(fig)


def save_feature_importance(best_models: dict[str, Pipeline]) -> pd.DataFrame:
    rf = best_models.get("Random Forest")
    if rf is None:
        return pd.DataFrame()
    importances = rf.named_steps["model"].feature_importances_
    importance = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": importances})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(REPORTS_DIR / "feature_importance_random_forest.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=importance, x="importance", y="feature", ax=ax)
    ax.set_title("Importância das variáveis - Random Forest")
    ax.set_xlabel("Importância")
    ax.set_ylabel("Característica")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance_random_forest.png", dpi=180)
    plt.close(fig)
    return importance


def write_summary(
    data: pd.DataFrame,
    baseline: pd.DataFrame,
    optimized: pd.DataFrame,
    best_params: dict[str, dict[str, object]],
    feature_importance: pd.DataFrame,
) -> None:
    best_row = optimized.sort_values(["f1_macro", "acuracia"], ascending=False).iloc[0]
    summary = {
        "dataset": {
            "source": "UCI Machine Learning Repository - Seeds Dataset",
            "url": "https://archive.ics.uci.edu/dataset/236/seeds",
            "instances": int(len(data)),
            "features": len(FEATURE_COLUMNS),
            "missing_values": int(data[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum()),
            "classes": data["variety"].value_counts().to_dict(),
        },
        "best_model": {
            "name": best_row["modelo"],
            "accuracy": float(best_row["acuracia"]),
            "precision_macro": float(best_row["precisao_macro"]),
            "recall_macro": float(best_row["recall_macro"]),
            "f1_macro": float(best_row["f1_macro"]),
            "best_params": best_params[str(best_row["modelo"])]["best_params"],
        },
        "baseline": baseline.to_dict(orient="records"),
        "optimized": optimized.to_dict(orient="records"),
        "top_features_random_forest": feature_importance.head(3).to_dict(orient="records") if not feature_importance.empty else [],
        "insights": [
            "As três classes possuem 70 amostras cada, portanto o conjunto é balanceado.",
            "Não foram encontrados valores ausentes no dataset.",
            "Área, perímetro, comprimento e largura do núcleo apresentam forte correlação e ajudam a separar as variedades.",
            "A padronização é necessária para modelos sensíveis à escala, principalmente KNN e SVM.",
            "Modelos de margem e distância tiveram desempenho competitivo para o problema por causa da separação geométrica das classes.",
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    data = load_dataset()
    descriptive_statistics(data)
    plot_eda(data)

    x_train, x_test, y_train, y_test = split_data(data)
    models = build_models()
    baseline_metrics, _ = baseline_training(models, x_train, x_test, y_train, y_test)
    optimized_metrics, optimized_models, best_params = optimize_models(models, x_train, x_test, y_train, y_test)

    plot_model_comparison(baseline_metrics, optimized_metrics)
    feature_importance = save_feature_importance(optimized_models)

    best_model_name = optimized_metrics.sort_values(["f1_macro", "acuracia"], ascending=False).iloc[0]["modelo"]
    joblib.dump(optimized_models[str(best_model_name)], BEST_MODEL_PATH)

    write_summary(data, baseline_metrics, optimized_metrics, best_params, feature_importance)

    print(f"Dataset tratado: {CLEAN_DATA_PATH}")
    print(f"Métricas baseline: {METRICS_PATH}")
    print(f"Métricas otimizadas: {OPTIMIZED_METRICS_PATH}")
    print(f"Melhor modelo: {best_model_name}")
    print(f"Modelo salvo: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
