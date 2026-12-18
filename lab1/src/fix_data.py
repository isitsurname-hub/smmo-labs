"""Приводит data/feature_matrix.csv к эталонному формату (38 колонок).

Трансформация:
  1. Пустой Unnamed-столбец  → gpu_type
  2. Второй url               → url_1
  3. panel_class_ord из pannel_type: LCD→1, OLED→3, иначе→0
  4. cpu_brand = cpu_type
  5. panel_class = pannel_type (в конец)
  6. перестановка колонок в эталонный порядок
  7. числовые колонки → float (запятые → точки)
"""
import pandas as pd
from pathlib import Path

TARGET_ORDER = [
    "ram_gb", "storage_gb", "screen_size_inch", "cpu_rate", "gpu_rate",
    "panel_class_ord", "cpu_brand", "gpu_type", "os", "category", "price_rub",
    "panel_class_LCD_BUDGET", "panel_class_OLED", "panel_class_UNKNOWN",
    "cpu_brand_Apple", "cpu_brand_Intel", "cpu_brand_Qualcomm",
    "gpu_type_discrete_nvidia", "gpu_type_integrated",
    "os_Linux", "os_Windows 10", "os_Windows 11", "os_macOS", "os_unknown",
    "category_gaming", "category_office", "category_ultrabook",
    "brand", "url", "url_1", "weight_kg", "battery_wh", "refresh_rate_hz",
    "source", "name", "pannel_type", "cpu_type", "panel_class",
]

# Эти колонки должны быть числами в CSV
NUMERIC_COLS = [
    "ram_gb", "storage_gb", "screen_size_inch", "cpu_rate", "gpu_rate",
    "panel_class_ord", "price_rub",
    "weight_kg", "battery_wh", "refresh_rate_hz",
]


def _panel_to_ord(value):
    if pd.isna(value):
        return 0
    return {"LCD": 1, "OLED": 3}.get(str(value).strip().upper(), 0)


def fix_csv():
    path = Path(__file__).resolve().parents[1] / "data" / "feature_matrix.csv"
    print(f"Reading: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"Original shape: {df.shape}")

    # 1. Пустой / Unnamed-столбец → gpu_type
    for c in list(df.columns):
        if str(c).startswith("Unnamed:") or c in ("", "nan", "None"):
            df = df.rename(columns={c: "gpu_type"})
            break

    # 2. Второй url (pandas → 'url.1') → url_1
    url_like = [c for c in df.columns if c.startswith("url")]
    if len(url_like) >= 2:
        df = df.rename(columns={url_like[1]: "url_1"})

    # 3. panel_class_ord
    if "pannel_type" not in df.columns:
        raise KeyError(f"Нет 'pannel_type'. Есть: {list(df.columns)}")
    df["panel_class_ord"] = df["pannel_type"].apply(_panel_to_ord).astype(int)

    # 4. cpu_brand = cpu_type
    if "cpu_brand" not in df.columns:
        if "cpu_type" not in df.columns:
            raise KeyError(f"Нет 'cpu_brand'/'cpu_type'. Есть: {list(df.columns)}")
        df["cpu_brand"] = df["cpu_type"]

    # 5. panel_class = pannel_type
    if "panel_class" not in df.columns:
        df["panel_class"] = df["pannel_type"]

    # 6. Перестановка
    missing = [c for c in TARGET_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"Нет колонок: {missing}")
    df = df[TARGET_ORDER]

    # 7. Числовые колонки: запятая → точка, затем float
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = (
                df[c].astype(str)
                     .str.replace(",", ".", regex=False)
                     .str.replace("\u00a0", "", regex=False)
                     .str.strip()
            )
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 8. Сохранение
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n✅ Saved: {path}  shape={df.shape}")
    print("panel_class_ord:", df["panel_class_ord"].value_counts().sort_index().to_dict())
    print("\ndtypes числовых колонок:")
    print(df[NUMERIC_COLS].dtypes.to_string())
    print("\nпервые 3 значения screen_size_inch:",
          df["screen_size_inch"].head(3).tolist())


if __name__ == "__main__":
    fix_csv()
