"""Все настройки проекта в одном месте."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT  = PROJECT_ROOT / "output"

CONFIG = {
    # --- пути ---
    "project_root":     PROJECT_ROOT,
    "data_dir":         PROJECT_ROOT / "data",
    "credentials_path": PROJECT_ROOT / "credentials" / "key.json",
    "processed_csv":    PROJECT_ROOT / "data" / "feature_matrix.csv",

    # --- вывод ---
    "output_root":       OUTPUT_ROOT,
    "output_dir":        OUTPUT_ROOT / "figures",   # графики блоков 1–3
    "output_target_dir": OUTPUT_ROOT / "target",    # анализ целевой + регрессия

    # --- Google Sheets (единственная рабочая таблица) ---
    "spreadsheet_id": "179qi1xoYTTJqxj1BpDzbLKecilqxqU4JYnr-SmHjnII",
    "sheet_name":     "feature_matrix",

    # --- схема признаков ---
    "target": "price_rub",
    "numeric_features": [
        "ram_gb", "storage_gb", "screen_size_inch", "cpu_rate", "gpu_rate",
    ],
    "ordinal_features":     ["panel_class_ord"],
    "categorical_features": ["cpu_brand", "gpu_type", "os", "category"],

    # --- вывод графиков ---
    "save_figures": False,
    "dpi": 150,

    # --- нормализация ---
    "normalized_csv":       PROJECT_ROOT / "data" / "feature_matrix_normalized.csv",
    "normalization_method": "standard",   # "standard" | "minmax" | "robust" | "maxabs"
}

CONFIG["num_ord_features"]   = CONFIG["numeric_features"] + CONFIG["ordinal_features"]
CONFIG["all_model_features"] = CONFIG["num_ord_features"] + CONFIG["categorical_features"]


def ensure_dirs(cfg=CONFIG):
    """Создаёт data/, output/figures/, output/target/, credentials/."""
    cfg["data_dir"].mkdir(parents=True, exist_ok=True)
    cfg["output_dir"].mkdir(parents=True, exist_ok=True)
    cfg["output_target_dir"].mkdir(parents=True, exist_ok=True)
    cfg["credentials_path"].parent.mkdir(parents=True, exist_ok=True)
