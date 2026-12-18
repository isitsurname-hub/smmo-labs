"""Загрузка, сохранение и синхронизация с Google Sheets.

Единственная рабочая таблица: лист 'feature_matrix'.
Локальная копия: data/feature_matrix.csv.

  pull_from_sheet(cfg)  — Sheets -> локальный CSV
  push_to_sheet(df, cfg) — локальный DataFrame -> Sheets
"""
import json
import gspread
import pandas as pd

from config import CONFIG


# ============================================================
# Локальный источник
# ============================================================
def load_processed(cfg=CONFIG):
    """Читает data/feature_matrix.csv."""
    path = cfg["processed_csv"]
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}.\n"
            f"Сделай 'python main.py pull' или положи CSV вручную."
        )
    df = pd.read_csv(path)
    print(f"Loaded processed: {df.shape}")
    return df


def load_mapping_panel(cfg=CONFIG):
    """Читает data/mapping_panel_class.json (код -> категория панели)."""
    path = cfg["data_dir"] / "mapping_panel_class.json"
    if not path.exists():
        print(f"  ! mapping не найден: {path}")
        return {}
    with open(path, encoding="utf-8") as f:
        mapping = json.load(f)
    print("Loaded mapping panel_class:", mapping)
    return mapping


# ============================================================
# Синхронизация с Google Sheets
# ============================================================
def _df_to_sheet_values(df):
    """Готовит список списков для записи в Sheets, аккуратно с NaN/NA."""
    df_out = df.copy()
    for c in df_out.columns:
        if str(df_out[c].dtype) == "Int64":
            df_out[c] = df_out[c].astype(str).replace("<NA>", "")
        elif df_out[c].dtype == "float64":
            df_out[c] = df_out[c].apply(lambda x: "" if pd.isna(x) else x)
        else:
            df_out[c] = df_out[c].fillna("").astype(str)

    return [df_out.columns.tolist()] + df_out.values.tolist()


def push_to_sheet(df, cfg=CONFIG):
    """Заливает DataFrame в лист 'feature_matrix' (перезаписывает)."""
    gc = gspread.service_account(filename=str(cfg["credentials_path"]))
    sh = gc.open_by_key(cfg["spreadsheet_id"])
    ws = sh.worksheet(cfg["sheet_name"])

    ws.clear()   # очищаем лист перед заливкой

    values = _df_to_sheet_values(df)
    ws.update(values, value_input_option="USER_ENTERED")

    # косметика
    ws.format("1:1", {"textFormat": {"bold": True}})
    ws.freeze(rows=1)

    print(f"✅ Залито в '{cfg['sheet_name']}': "
          f"{df.shape[0]} строк × {df.shape[1]} столбцов")
    print(f"Открыть: https://docs.google.com/spreadsheets/d/"
          f"{cfg['spreadsheet_id']}/edit")
    return ws


def pull_from_sheet(cfg=CONFIG):
    """Скачивает лист 'feature_matrix' в data/feature_matrix.csv."""
    gc = gspread.service_account(filename=str(cfg["credentials_path"]))
    sh = gc.open_by_key(cfg["spreadsheet_id"])
    ws = sh.worksheet(cfg["sheet_name"])

    values = ws.get_all_values()
    header = [c.strip() for c in values[0]]
    rows   = values[1:]
    df = pd.DataFrame(rows, columns=header)

    # Приводим типы по конфигу — Sheets возвращает всё строками
    numeric_cols = (cfg["numeric_features"]
                    + cfg["ordinal_features"]
                    + [cfg["target"]])
    for c in numeric_cols:
        if c in df.columns:
            df[c] = (df[c].astype(str)
                          .str.replace(",", ".", regex=False)
                          .str.replace(" ", "", regex=False))
            df[c] = pd.to_numeric(df[c], errors="coerce")

    path = cfg["processed_csv"]
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"✅ Скачано из '{cfg['sheet_name']}' -> {path}: {df.shape}")
    return df


# ============================================================
# Локальные сохранения
# ============================================================
def save_dataframe(df, filename, cfg=CONFIG):
    cfg["data_dir"].mkdir(parents=True, exist_ok=True)
    path = cfg["data_dir"] / filename

    if filename.endswith(".xlsx"):
        df.to_excel(path, index=False)
    elif filename.endswith(".parquet"):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")

    print("Saved:", path)
    return path


def save_mapping(mapping, name, cfg=CONFIG):
    cfg["data_dir"].mkdir(parents=True, exist_ok=True)
    path = cfg["data_dir"] / f"mapping_{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print("Saved mapping:", path)
    return path