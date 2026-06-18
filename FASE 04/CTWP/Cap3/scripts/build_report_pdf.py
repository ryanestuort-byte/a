from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
OUTPUT_PATH = REPORTS_DIR / "seeds_classification_report.pdf"


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text.replace("\n", "<br/>"), style)


def table_from_dataframe(df: pd.DataFrame, max_rows: int = 8) -> Table:
    small = df.head(max_rows).copy()
    rows = [small.columns.tolist()] + small.round(4).astype(str).values.tolist()
    table = Table(rows, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#941B80")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d5d5d5")),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def main() -> None:
    summary = json.loads((REPORTS_DIR / "summary.json").read_text(encoding="utf-8"))
    baseline = pd.read_csv(REPORTS_DIR / "model_metrics.csv")
    optimized = pd.read_csv(REPORTS_DIR / "optimized_model_metrics.csv")
    best = summary["best_model"]

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleFiap",
            parent=styles["Title"],
            fontSize=20,
            leading=25,
            textColor=colors.HexColor("#20242a"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeadingFiap",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#941B80"),
            spaceBefore=10,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyFiap",
            parent=styles["BodyText"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#27313d"),
            spaceAfter=7,
        )
    )

    doc = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
    )

    story = [
        Paragraph("Da Terra ao Código: Classificação de Grãos com Machine Learning", styles["TitleFiap"]),
        p(
            "Atividade IR ALÉM - FASE 04 / CTWP / Cap3<br/>"
            "Integrantes: RYAN PABLO CORREA DE PAULA - RM570587; "
            "MATHEUS KAUÃ DA SILVA - RM569379.",
            styles["BodyFiap"],
        ),
        Paragraph("Resumo", styles["HeadingFiap"]),
        p(
            "Este relatório apresenta uma solução CRISP-DM para classificação de variedades "
            "de trigo do Seeds Dataset da UCI. Foram comparados KNN, SVM, Random Forest, "
            "Naive Bayes e Regressão Logística, com otimização por Grid Search.",
            styles["BodyFiap"],
        ),
        Paragraph("Dataset", styles["HeadingFiap"]),
        p(
            f"O conjunto possui {summary['dataset']['instances']} amostras, "
            f"{summary['dataset']['features']} características numéricas e "
            f"{summary['dataset']['missing_values']} valores ausentes. As classes são "
            "Kama, Rosa e Canadian, com 70 amostras cada.",
            styles["BodyFiap"],
        ),
        Paragraph("Métricas baseline", styles["HeadingFiap"]),
        table_from_dataframe(baseline),
        Spacer(1, 0.3 * cm),
        Paragraph("Métricas otimizadas", styles["HeadingFiap"]),
        table_from_dataframe(optimized),
        Spacer(1, 0.3 * cm),
        Paragraph("Melhor modelo", styles["HeadingFiap"]),
        p(
            f"O melhor modelo final foi {best['name']}, com acurácia {best['accuracy']:.4f}, "
            f"precisão macro {best['precision_macro']:.4f}, recall macro {best['recall_macro']:.4f} "
            f"e F1 macro {best['f1_macro']:.4f}.",
            styles["BodyFiap"],
        ),
        PageBreak(),
        Paragraph("Visualizações", styles["HeadingFiap"]),
    ]

    for image_name in [
        "correlation_heatmap.png",
        "model_comparison_f1.png",
        "feature_importance_random_forest.png",
        "confusion_matrix_random_forest_optimized.png",
    ]:
        image_path = FIGURES_DIR / image_name
        if image_path.exists():
            story.append(Image(str(image_path), width=16.5 * cm, height=10.0 * cm))
            story.append(Spacer(1, 0.25 * cm))

    story.extend(
        [
            Paragraph("Conclusão", styles["HeadingFiap"]),
            p(
                "A análise confirma que a classificação automática de grãos é viável com "
                "características físicas simples. A padronização favorece modelos baseados "
                "em distância e margem, enquanto o Random Forest fornece boa performance e "
                "interpretação por importância de variáveis.",
                styles["BodyFiap"],
            ),
        ]
    )

    doc.build(story)
    print(f"Relatório PDF gerado em {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
