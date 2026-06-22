from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Iterable

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


DEFAULT_INPUT = BASE_DIR / "Production_RawDataSet.csv"
DEFAULT_OUTPUT = BASE_DIR / "sensores_limpios.csv"
DEFAULT_FIGURES_DIR = BASE_DIR / "figuras"
DEFAULT_REPORT = BASE_DIR / "reporte_ejecutivo.pdf"

NUMERIC_COLUMNS = ["temperatura_c", "presion_psi", "vibracion_mm_s", "potencia_kw"]
CATEGORICAL_COLUMNS = ["inspectedby", "maquina_id", "estado_operativo", "tecnico_responsable", "lote_produccion"]
EXPECTED_STATES = {"OPERATIVO", "MANTENIMIENTO", "FALLADO"}
EXPECTED_INSPECTION_TYPES = {"auto", "inspect", "demand"}
PHYSICAL_RANGES = {
    "temperatura_c": (0, 120),
    "presion_psi": (0, 100),
    "vibracion_mm_s": (0, 20),
    "potencia_kw": (1, 30),
}
IDENTIFICATION_LINES = [
    "UNIVERSIDAD DE SAN CARLOS DE GUATEMALA",
    "FACULTAD DE INGENIERÍA",
    "ESCUELA DE CIENCIAS Y SISTEMAS",
    "SEMINARIO DE SISTEMAS 2",
    "ING. MARLON FRANCISCO ORELLANA LOPEZ",
    "",
    "Nombre: Abdiel Fernando José Otzoy Otzín",
    "Carnet: 202300350",
    "",
    "Tarea Segundo Parcial",
]


def read_raw_dataset(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de entrada: {input_path}")

    return pd.read_csv(
        input_path,
        sep=";",
        dtype=str,
        na_values=["", " ", "null", "NULL", "N/A", "n/a", "NA"],
        keep_default_na=True,
    )


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {column: column.strip().lower().replace(" ", "_") for column in df.columns}
    return df.rename(columns=renamed)


def count_missing(df: pd.DataFrame) -> pd.DataFrame:
    missing_count = df.isna().sum()
    missing_pct = missing_count.div(len(df)).mul(100).round(2)
    return pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct})


def count_invalid_dates(raw_values: pd.Series, parsed_values: pd.Series) -> int:
    return int(raw_values.notna().sum() - parsed_values.notna().sum())


def parse_datetime_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    cleaned = df.copy()
    log: list[dict[str, object]] = []

    raw_fecha = cleaned["fecha_hora"].copy()
    cleaned["fecha_hora"] = pd.to_datetime(cleaned["fecha_hora"], dayfirst=True, errors="coerce")
    future_mask = cleaned["fecha_hora"].dt.year.gt(2025).fillna(False)
    future_count = int(future_mask.sum())
    cleaned.loc[future_mask, "fecha_hora"] = pd.NaT

    invalid_fecha_count = count_invalid_dates(raw_fecha, cleaned["fecha_hora"]) + future_count
    log.append(
        issue_record(
            "Fechas de lectura inconsistentes",
            f"{invalid_fecha_count} registros con fecha inválida, futura o fuera del periodo esperado.",
            "Se parseó `fecha_hora` con formato día/mes/año y las fechas fuera de 2025 se trataron como faltantes.",
            invalid_fecha_count,
        )
    )

    raw_timestamp = cleaned["time_stamp"].copy()
    cleaned["time_stamp"] = pd.to_datetime(cleaned["time_stamp"], errors="coerce")
    invalid_timestamp_count = count_invalid_dates(raw_timestamp, cleaned["time_stamp"])
    log.append(
        issue_record(
            "Timestamp de carga inválido",
            f"{invalid_timestamp_count} registros tenían minutos imposibles en `time_stamp`.",
            "Se convirtieron timestamps inválidos a valores faltantes para no contaminar el análisis.",
            invalid_timestamp_count,
        )
    )

    cleaned["fecha_hora"] = cleaned["fecha_hora"].ffill().bfill()
    cleaned["time_stamp"] = cleaned["time_stamp"].ffill().bfill()
    return cleaned, log


def issue_record(problem: str, evidence: str, solution: str, affected_rows: int) -> dict[str, object]:
    return {
        "problema": problem,
        "evidencia": evidence,
        "solucion_aplicada": solution,
        "filas_afectadas": int(affected_rows),
    }


def normalize_machine_id(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper()
    if not text:
        return np.nan
    if text.startswith("M") and text[1:3].isdigit():
        return f"M{text[1:3]}"
    return np.nan


def normalize_lot(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper().replace("/", "-").replace("X", "-")
    if text.startswith("LOT") and not text.startswith("LOT-"):
        text = text.replace("LOT", "LOT-", 1)
    return text if text.startswith("LOT-") else np.nan


def normalize_text_categories(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    cleaned = df.copy()
    log: list[dict[str, object]] = []

    original_machine = cleaned["maquina_id"].copy()
    cleaned["maquina_id"] = cleaned["maquina_id"].map(normalize_machine_id)
    machine_changes = int((original_machine.fillna("") != cleaned["maquina_id"].fillna("")).sum())
    log.append(
        issue_record(
            "IDs de máquina inconsistentes o faltantes",
            f"{machine_changes} valores como `M04D` o vacíos no seguían el catálogo M01-M12.",
            "Se estandarizaron IDs a formato MNN y se imputaron faltantes con propagación temporal.",
            machine_changes,
        )
    )
    cleaned["maquina_id"] = cleaned["maquina_id"].ffill().bfill()

    original_lot = cleaned["lote_produccion"].copy()
    cleaned["lote_produccion"] = cleaned["lote_produccion"].map(normalize_lot)
    lot_changes = int((original_lot.fillna("") != cleaned["lote_produccion"].fillna("")).sum())
    cleaned["lote_produccion"] = fill_by_group_mode(cleaned, "lote_produccion", "maquina_id")
    log.append(
        issue_record(
            "Lotes de producción mal escritos",
            f"{lot_changes} valores estaban vacíos o usaban formatos como LOTx001/LOT/001.",
            "Se normalizaron al patrón LOT-### y se imputaron faltantes por moda de máquina.",
            lot_changes,
        )
    )

    cleaned["inspectedby"] = cleaned["inspectedby"].str.strip().str.lower()
    invalid_inspection = ~cleaned["inspectedby"].isin(EXPECTED_INSPECTION_TYPES)
    invalid_inspection_count = int(invalid_inspection.sum())
    cleaned.loc[invalid_inspection, "inspectedby"] = np.nan
    cleaned["inspectedby"] = cleaned["inspectedby"].fillna(cleaned["inspectedby"].mode(dropna=True).iloc[0])
    log.append(
        issue_record(
            "Tipo de inspección faltante o inválido",
            f"{invalid_inspection_count} registros no tenían un tipo válido de inspección.",
            "Se limitaron los valores a auto/inspect/demand y se imputó por moda global.",
            invalid_inspection_count,
        )
    )

    cleaned["estado_operativo"] = cleaned["estado_operativo"].str.strip().str.upper()
    invalid_state = ~cleaned["estado_operativo"].isin(EXPECTED_STATES)
    cleaned.loc[invalid_state, "estado_operativo"] = np.nan
    cleaned["estado_operativo"] = cleaned["estado_operativo"].fillna("OPERATIVO")

    original_technician = cleaned["tecnico_responsable"].copy()
    cleaned["tecnico_responsable"] = cleaned["tecnico_responsable"].apply(clean_technician_name)
    technician_changes = int((original_technician.fillna("") != cleaned["tecnico_responsable"].fillna("")).sum())
    cleaned["tecnico_responsable"] = fill_by_group_mode(cleaned, "tecnico_responsable", "maquina_id")
    cleaned["tecnico_responsable"] = cleaned["tecnico_responsable"].fillna("Sin asignar")
    log.append(
        issue_record(
            "Técnicos responsables faltantes o con ruido",
            f"{technician_changes} registros tenían técnico vacío, N/A o textos no informativos.",
            "Se limpiaron nombres inválidos y se imputaron por técnico más frecuente de cada máquina.",
            technician_changes,
        )
    )

    return cleaned, log


def clean_technician_name(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = " ".join(str(value).strip().split())
    if not text or text.upper() in {"N/A", "NA", "NULL"}:
        return np.nan
    if len(set(text.lower())) <= 2:
        return np.nan
    return text.title()


def fill_by_group_mode(df: pd.DataFrame, target_column: str, group_column: str) -> pd.Series:
    result = df[target_column].copy()
    group_modes = df.groupby(group_column)[target_column].agg(lambda values: safe_mode(values))
    missing_mask = result.isna()
    result.loc[missing_mask] = df.loc[missing_mask, group_column].map(group_modes)
    if result.isna().any():
        result = result.fillna(safe_mode(result))
    return result


def safe_mode(values: Iterable[object]) -> object:
    modes = pd.Series(values).dropna().mode()
    return modes.iloc[0] if not modes.empty else np.nan


def clean_numeric_values(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    cleaned = df.copy()
    log: list[dict[str, object]] = []

    for column in NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    missing_numeric = int(cleaned[NUMERIC_COLUMNS].isna().sum().sum())
    log.append(
        issue_record(
            "Valores faltantes en variables numéricas clave",
            f"{missing_numeric} celdas numéricas estaban vacías o no eran convertibles.",
            "Se convirtieron a NaN para imputación controlada posterior.",
            missing_numeric,
        )
    )

    out_of_range_count = 0
    for column, (minimum, maximum) in PHYSICAL_RANGES.items():
        invalid_mask = cleaned[column].notna() & ~cleaned[column].between(minimum, maximum)
        out_of_range_count += int(invalid_mask.sum())
        cleaned.loc[invalid_mask, column] = np.nan
    log.append(
        issue_record(
            "Valores fuera de rango físico",
            f"{out_of_range_count} mediciones violaban límites físicos razonables.",
            "Se reemplazaron por NaN valores imposibles como temperaturas negativas, presión 999.9 o potencia casi cero.",
            out_of_range_count,
        )
    )

    iqr_outlier_count = 0
    for column in NUMERIC_COLUMNS:
        outlier_mask = iqr_outlier_mask(cleaned[column])
        iqr_outlier_count += int(outlier_mask.sum())
        cleaned.loc[outlier_mask, column] = np.nan
    log.append(
        issue_record(
            "Outliers extremos por distribución",
            f"{iqr_outlier_count} mediciones quedaron fuera del rango IQR esperado.",
            "Se trataron como faltantes para evitar que distorsionen medias, correlaciones y visualizaciones.",
            iqr_outlier_count,
        )
    )

    for column in NUMERIC_COLUMNS:
        cleaned[column] = impute_numeric_by_machine(cleaned, column)

    return cleaned, log


def iqr_outlier_mask(series: pd.Series) -> pd.Series:
    values = series.dropna()
    if values.empty:
        return pd.Series(False, index=series.index)
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0 or math.isnan(iqr):
        return pd.Series(False, index=series.index)
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series.notna() & ~series.between(lower, upper)


def impute_numeric_by_machine(df: pd.DataFrame, column: str) -> pd.Series:
    result = df[column].copy()
    medians_by_machine = df.groupby("maquina_id")[column].transform("median")
    result = result.fillna(medians_by_machine)
    return result.fillna(result.median())


def remove_semantic_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    cleaned = df.copy()
    cleaned["fecha_hora_aprox_15min"] = cleaned["fecha_hora"].dt.round("15min")
    duplicate_mask = cleaned.duplicated(subset=["maquina_id", "fecha_hora_aprox_15min"], keep="first")
    duplicate_count = int(duplicate_mask.sum())
    cleaned = cleaned.loc[~duplicate_mask].drop(columns=["fecha_hora_aprox_15min"])
    log = [
        issue_record(
            "Duplicados semánticos por máquina y fecha aproximada",
            f"{duplicate_count} registros repetían máquina y ventana temporal de 15 minutos.",
            "Se conservó el primer registro por máquina y tiempo aproximado; si no había duplicados, no se eliminaron filas.",
            duplicate_count,
        )
    ]
    return cleaned.reset_index(drop=True), log


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    before_missing = count_missing(raw_df)
    cleaned = normalize_column_names(raw_df)
    cleaning_log: list[dict[str, object]] = []

    cleaned, date_log = parse_datetime_columns(cleaned)
    cleaning_log.extend(date_log)
    cleaned, categorical_log = normalize_text_categories(cleaned)
    cleaning_log.extend(categorical_log)
    cleaned, numeric_log = clean_numeric_values(cleaned)
    cleaning_log.extend(numeric_log)
    cleaned, duplicate_log = remove_semantic_duplicates(cleaned)
    cleaning_log.extend(duplicate_log)

    cleaned["id_sensor"] = pd.to_numeric(cleaned["id_sensor"], errors="coerce").astype("Int64")
    cleaned = cleaned.sort_values(["fecha_hora", "maquina_id", "id_sensor"]).reset_index(drop=True)
    after_missing = count_missing(cleaned)
    log_df = pd.DataFrame(cleaning_log)
    return cleaned, log_df, before_missing, after_missing


def build_summary_tables(df: pd.DataFrame, before_missing: pd.DataFrame, after_missing: pd.DataFrame) -> dict[str, pd.DataFrame]:
    numeric_summary = df[NUMERIC_COLUMNS].describe().T.round(2)
    central_tendency = pd.DataFrame(
        {
            "media": df[NUMERIC_COLUMNS].mean(),
            "mediana": df[NUMERIC_COLUMNS].median(),
            "moda": [safe_mode(df[column]) for column in NUMERIC_COLUMNS],
            "desv_std": df[NUMERIC_COLUMNS].std(),
        }
    ).round(2)
    missing_comparison = before_missing.join(after_missing, lsuffix="_antes", rsuffix="_despues").fillna(0)
    state_by_machine = pd.crosstab(df["maquina_id"], df["estado_operativo"])
    return {
        "numeric_summary": numeric_summary,
        "central_tendency": central_tendency,
        "missing_comparison": missing_comparison,
        "state_by_machine": state_by_machine,
        "correlation": df[NUMERIC_COLUMNS].corr().round(3),
    }


def create_visualizations(df: pd.DataFrame, figures_dir: Path) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    figures: dict[str, Path] = {}

    figures["histograms"] = figures_dir / "histogramas_variables_numericas.png"
    plot_histograms(df, figures["histograms"])

    figures["boxplots"] = figures_dir / "boxplots_outliers.png"
    plot_boxplots(df, figures["boxplots"])

    figures["correlation"] = figures_dir / "mapa_correlacion.png"
    plot_correlation_heatmap(df, figures["correlation"])

    figures["states"] = figures_dir / "estado_por_maquina.png"
    plot_state_by_machine(df, figures["states"])
    return figures


def plot_histograms(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, column in zip(axes.ravel(), NUMERIC_COLUMNS):
        sns.histplot(data=df, x=column, hue="estado_operativo", kde=True, bins="auto", ax=ax)
        ax.set_title(f"Distribución de {column}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame, output_path: Path) -> None:
    melted = df.melt(id_vars="estado_operativo", value_vars=NUMERIC_COLUMNS, var_name="variable", value_name="valor")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(data=melted, x="variable", y="valor", hue="estado_operativo", ax=ax)
    ax.set_title("Evaluación de outliers por variable y estado operativo")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    corr = df[NUMERIC_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Mapa de correlación de variables numéricas")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_state_by_machine(df: pd.DataFrame, output_path: Path) -> None:
    counts = df.groupby(["maquina_id", "estado_operativo"]).size().reset_index(name="conteo")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=counts, x="maquina_id", y="conteo", hue="estado_operativo", ax=ax)
    ax.set_title("Registros por máquina y estado operativo")
    ax.set_xlabel("Máquina")
    ax.set_ylabel("Número de registros")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_supporting_outputs(
    cleaned_df: pd.DataFrame,
    cleaning_log: pd.DataFrame,
    summary_tables: dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    cleaned_df.to_csv(output_path, index=False, encoding="utf-8")
    cleaning_log.to_csv(BASE_DIR / "reporte_limpieza.csv", index=False, encoding="utf-8")
    for name, table in summary_tables.items():
        table.to_csv(BASE_DIR / f"eda_{name}.csv", encoding="utf-8")


def build_pdf_report(
    report_path: Path,
    cleaned_df: pd.DataFrame,
    cleaning_log: pd.DataFrame,
    summary_tables: dict[str, pd.DataFrame],
    figures: dict[str, Path],
) -> None:
    styles = get_report_styles()
    doc = SimpleDocTemplate(
        str(report_path),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    story: list[object] = []

    story.extend(title_section(styles, cleaned_df))
    story.extend(cleaning_section(styles, cleaning_log))
    story.append(PageBreak())
    story.extend(eda_section(styles, summary_tables, figures))
    story.append(PageBreak())
    story.extend(recommendations_section(styles, cleaned_df, summary_tables))

    doc.build(story)


def get_report_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    base["Title"].fontSize = 18
    base["Title"].leading = 22
    base["Heading1"].fontSize = 13
    base["Heading1"].leading = 16
    base["BodyText"].fontSize = 8.5
    base["BodyText"].leading = 11
    base.add(ParagraphStyle(name="Small", parent=base["BodyText"], fontSize=7, leading=9))
    return base


def title_section(styles: dict[str, ParagraphStyle], df: pd.DataFrame) -> list[object]:
    period = f"{df['fecha_hora'].min():%d/%m/%Y %H:%M} a {df['fecha_hora'].max():%d/%m/%Y %H:%M}"
    failed_count = int((df["estado_operativo"] == "FALLADO").sum())
    identification_text = "<br/>".join(IDENTIFICATION_LINES)
    content: list[object] = [
        Paragraph(identification_text, styles["BodyText"]),
        Spacer(1, 0.18 * inch),
        Paragraph("Reporte ejecutivo: Limpieza y EDA de sensores IoT", styles["Title"]),
        Spacer(1, 0.12 * inch),
        Paragraph(
            "Industrias Metalmecánicas del Norte instrumentó 12 máquinas críticas con sensores IoT. "
            "El objetivo de este análisis es dejar los datos listos para exploración y extraer señales útiles "
            "para decisiones de mantenimiento predictivo.",
            styles["BodyText"],
        ),
        Spacer(1, 0.12 * inch),
        compact_table(
            [
                ["Métrica", "Valor"],
                ["Registros limpios", str(len(df))],
                ["Máquinas", str(df["maquina_id"].nunique())],
                ["Periodo analizado", period],
                ["Registros fallados", str(failed_count)],
            ],
            [2.1 * inch, 4.7 * inch],
        ),
    ]
    return content


def cleaning_section(styles: dict[str, ParagraphStyle], cleaning_log: pd.DataFrame) -> list[object]:
    rows = [["Problema", "Solución", "Filas"]]
    for _, row in cleaning_log.head(10).iterrows():
        rows.append(
            [
                Paragraph(str(row["problema"]), styles["Small"]),
                Paragraph(str(row["solucion_aplicada"]), styles["Small"]),
                str(row["filas_afectadas"]),
            ]
        )
    return [
        Spacer(1, 0.15 * inch),
        Paragraph("Data Cleaning: problemas encontrados y tratamiento", styles["Heading1"]),
        compact_table(rows, [1.75 * inch, 4.35 * inch, 0.6 * inch], font_size=7),
    ]


def eda_section(
    styles: dict[str, ParagraphStyle],
    summary_tables: dict[str, pd.DataFrame],
    figures: dict[str, Path],
) -> list[object]:
    central_rows = dataframe_to_table_rows(summary_tables["central_tendency"].reset_index(), max_rows=4)
    corr_rows = dataframe_to_table_rows(summary_tables["correlation"].reset_index(), max_rows=4)
    content: list[object] = [
        Paragraph("Exploración de datos", styles["Heading1"]),
        Paragraph(
            "Las medidas de tendencia central se calcularon sobre variables limpias e imputadas. "
            "Los gráficos permiten comparar distribuciones por estado operativo y revisar relaciones entre sensores.",
            styles["BodyText"],
        ),
        Spacer(1, 0.1 * inch),
        compact_table(central_rows, [1.4 * inch] * len(central_rows[0]), font_size=7),
        Spacer(1, 0.12 * inch),
    ]
    content.extend(image_block("Histogramas por estado operativo", figures["histograms"], 6.6, 3.8, styles))
    content.extend([
        Spacer(1, 0.08 * inch),
    ])
    content.extend(image_block("Boxplots para evaluación de outliers", figures["boxplots"], 6.6, 3.4, styles))
    content.extend([
        PageBreak(),
        Paragraph("Correlación y comportamiento por máquina", styles["Heading1"]),
        compact_table(corr_rows, [1.3 * inch] * len(corr_rows[0]), font_size=7),
        Spacer(1, 0.1 * inch),
    ])
    content.extend(image_block("Mapa de correlación", figures["correlation"], 5.6, 3.9, styles))
    content.extend([
        Spacer(1, 0.08 * inch),
    ])
    content.extend(image_block("Estados operativos por máquina", figures["states"], 6.6, 3.4, styles))
    return content


def recommendations_section(
    styles: dict[str, ParagraphStyle],
    df: pd.DataFrame,
    summary_tables: dict[str, pd.DataFrame],
) -> list[object]:
    failure_rates = df.assign(es_falla=df["estado_operativo"].eq("FALLADO")).groupby("maquina_id")["es_falla"].mean()
    top_failure_machine = failure_rates.sort_values(ascending=False).index[0]
    strongest_corr = strongest_abs_correlation(summary_tables["correlation"])
    recommendations = [
        f"Priorizar inspección preventiva en {top_failure_machine}, por concentrar la mayor proporción relativa de registros fallados.",
        "Monitorear temperatura, presión, vibración y potencia como señales conjuntas; no evaluar cada sensor de forma aislada.",
        "Registrar validaciones automáticas en origen para bloquear sentinelas como 999, horas imposibles y etiquetas de lote no estandarizadas.",
        "Usar el dataset limpio como base para un siguiente modelo supervisado de clasificación de fallos cuando exista mayor historial.",
    ]
    bullets = "<br/>".join(f"• {item}" for item in recommendations)
    return [
        Paragraph("Conclusiones y recomendaciones", styles["Heading1"]),
        Paragraph(
            f"El análisis corrigió problemas típicos de captura industrial: faltantes, ruido categórico, fechas inválidas, "
            f"valores físicamente imposibles y outliers extremos. La correlación más fuerte observada fue {strongest_corr}.",
            styles["BodyText"],
        ),
        Spacer(1, 0.12 * inch),
        Paragraph(bullets, styles["BodyText"]),
        Spacer(1, 0.18 * inch),
        Paragraph("Apéndice", styles["Heading1"]),
        Paragraph(
            "analisis_sensores.py<br/>"
            "sensores_limpios.csv",
            styles["BodyText"],
        ),
    ]


def strongest_abs_correlation(corr: pd.DataFrame) -> str:
    matrix = corr.abs().where(~np.eye(len(corr), dtype=bool))
    row, column = matrix.stack().idxmax()
    value = corr.loc[row, column]
    return f"{row} vs. {column} ({value:.2f})"


def image_block(title: str, path: Path, width_inches: float, height_inches: float, styles: dict[str, ParagraphStyle]) -> list[object]:
    return [
        Paragraph(title, styles["BodyText"]),
        Image(str(path), width=width_inches * inch, height=height_inches * inch),
    ]


def dataframe_to_table_rows(df: pd.DataFrame, max_rows: int) -> list[list[str]]:
    visible = df.head(max_rows).copy()
    visible.columns = [str(column) for column in visible.columns]
    rows = [visible.columns.tolist()]
    rows.extend(visible.astype(str).values.tolist())
    return rows


def compact_table(rows: list[list[object]], col_widths: list[float], font_size: int = 8) -> Table:
    table = Table(rows, repeatRows=1, colWidths=col_widths)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f4f6")]),
            ]
        )
    )
    return table


def run_analysis(input_path: Path, output_path: Path, figures_dir: Path, report_path: Path) -> None:
    raw_df = read_raw_dataset(input_path)
    cleaned_df, cleaning_log, before_missing, after_missing = clean_dataset(raw_df)
    summary_tables = build_summary_tables(cleaned_df, before_missing, after_missing)
    figures = create_visualizations(cleaned_df, figures_dir)
    save_supporting_outputs(cleaned_df, cleaning_log, summary_tables, output_path)
    build_pdf_report(report_path, cleaned_df, cleaning_log, summary_tables, figures)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Limpieza, EDA y reporte ejecutivo de sensores IoT.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Ruta del CSV crudo separado por punto y coma.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Ruta del CSV limpio a generar.")
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Directorio de gráficos generados.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Ruta del PDF ejecutivo.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_analysis(args.input, args.output, args.figures_dir, args.report)


if __name__ == "__main__":
    main()
