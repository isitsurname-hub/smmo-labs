"""Точка входа. CLI:

    python main.py                   — графики + матрицы + анализ целевой
    python main.py train             — линейная регрессия (обе модели)
    python main.py normalize         — нормализация (standard) + график сравнения
    python main.py normalize minmax  — минимаксная
    python main.py normalize robust  — робастная
    python main.py normalize maxabs  — масштабирование по |max|
    python main.py pull              — Google Sheets -> локальный CSV
    python main.py push              — локальный CSV -> Google Sheets

ВАЖНО: режимы 'run' и 'train' работают на нормализованной матрице.
Регрессия читает готовые matrix_planning.csv + matrix_results.csv
из output/target/; если их нет — они будут построены автоматически.
"""
import sys

from config import CONFIG, ensure_dirs
import data_io

import plots_1
import plots_2
import plots_3
import plots_target
import matrix_visualization
import normalization
import modeling


# ============================================================
# Загрузка с нормализацией
# ============================================================
def _load_normalized(cfg, method=None):
    """Читает исходный CSV, нормализует в памяти, сохраняет копию.

    Возвращает нормализованный DataFrame — он передаётся во все
    графики и в matrix_visualization.save_matrices().
    """
    if method is None:
        method = cfg["normalization_method"]

    df_orig = data_io.load_processed(cfg)
    df_norm = normalization.normalize_features(df_orig, cfg, method=method)
    df_norm.to_csv(cfg["normalized_csv"], index=False, encoding="utf-8-sig")
    print(f"  Нормализованная копия: {cfg['normalized_csv']}")
    return df_norm


def _ensure_matrices(cfg):
    """Гарантирует, что matrix_planning.csv, matrix_results.csv,
    matrix_levels.csv существуют. Если нет — строит их заново
    (нормализует исходные данные и сохраняет матрицы)."""
    path = cfg["output_target_dir"]
    filenames = ("matrix_planning.csv", "matrix_results.csv", "matrix_levels.csv")
    if all((path / filename).is_file() for filename in filenames):
        return
    print("Матрицы не найдены, строю заново...")
    df_norm = _load_normalized(cfg)
    matrix_visualization.save_matrices(df_norm, cfg)


# ============================================================
# Общие стадии
# ============================================================
def run_plots(df, cfg):
    print(">>> Блок 1: цель vs признаки")
    plots_1.plot_target_vs_features(df, cfg)

    print(">>> Блок 2: смешанная корреляционная матрица")
    plots_2.plot_mixed_correlation(df, cfg)

    print(">>> Блок 3: числовой x числовой")
    plots_3.plot_num_num_all(df, cfg)

    print(">>> Блок 4: матрицы уровней / планирования / результатов (CSV)")
    matrix_visualization.save_matrices(df, cfg)


def run_target_analysis(df, cfg):
    print(">>> Анализ целевой функции")
    plots_target.analyze_target(df, cfg)


# ============================================================
# CLI
# ============================================================
def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "run"
    ensure_dirs()

    # ---------- синхронизация ----------
    if action == "pull":
        print(">>> Google Sheets -> локальный CSV")
        data_io.pull_from_sheet(CONFIG)
        return

    if action == "push":
        print(">>> Локальный CSV -> Google Sheets")
        df = data_io.load_processed(CONFIG)
        data_io.push_to_sheet(df, CONFIG)
        return

    # ---------- нормализация (отдельный режим) ----------
    if action == "normalize":
        method = sys.argv[2] if len(sys.argv) > 2 else CONFIG["normalization_method"]
        CONFIG["save_figures"] = True
        df = data_io.load_processed(CONFIG)
        normalization.run_normalization(df, CONFIG, method=method)
        return

    # ---------- обучение регрессии ----------
    if action == "train":
        print(">>> Линейная регрессия (из matrix_planning.csv + matrix_results.csv)")
        CONFIG["save_figures"] = True
        _ensure_matrices(CONFIG)
        modeling.train_linear_regression(CONFIG)
        return

    # ---------- основной режим: графики + матрицы + анализ ----------
    print(">>> Режим: графики + матрицы + анализ целевой")
    CONFIG["save_figures"] = True

    df_norm = _load_normalized(CONFIG)
    data_io.load_mapping_panel(CONFIG)

    run_plots(df_norm, CONFIG)
    run_target_analysis(df_norm, CONFIG)


if __name__ == "__main__":
    main()
