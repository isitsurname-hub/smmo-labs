import pandas as pd
from config import CONFIG

# Эталон — только заголовок из txt (без строк-данных)
REF = [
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

df = pd.read_csv(CONFIG["processed_csv"], encoding="utf-8-sig")
print(f"shape: {df.shape}         (ожидается ~748 × 38)")
print(f"columns match: {list(df.columns) == REF}")
print(f"panel_class_ord values: {sorted(df['panel_class_ord'].unique().tolist())}")
print(f"pannel_type values:     {df['pannel_type'].unique().tolist()}")
print(f"gpu_type NaNs:          {df['gpu_type'].isna().sum()}")
print(f"panel_class NaNs:       {df['panel_class'].isna().sum()}")
