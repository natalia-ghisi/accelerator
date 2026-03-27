import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.stats import linregress
from pathlib import Path


# ============================================================
# CONFIGURAÇÕES GERAIS DE PLOT
# ============================================================
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11
})


# ============================================================
# FUNÇÃO AUXILIAR: AJUSTAR JANELA DO SAVITZKY-GOLAY
# ============================================================
def adjust_savgol_window(n_points, window_length, polyorder):
    """
    Ajusta a window_length para satisfazer as regras do Savitzky-Golay:
    - ímpar
    - <= número de pontos
    - > polyorder
    """
    wl = window_length

    if wl > n_points:
        wl = n_points if n_points % 2 == 1 else n_points - 1

    if wl % 2 == 0:
        wl -= 1

    min_wl = polyorder + 2
    if min_wl % 2 == 0:
        min_wl += 1

    if wl < min_wl:
        wl = min_wl

    if wl > n_points:
        wl = n_points if n_points % 2 == 1 else n_points - 1

    if wl <= polyorder:
        raise ValueError(
            f"Não há pontos suficientes para aplicar Savitzky-Golay: "
            f"n_points={n_points}, window_length={wl}, polyorder={polyorder}"
        )

    return wl


# ============================================================
# PROCESSAR UMA CURVA
# ============================================================
def process_curve(
    csv_file,
    x_col,  #Deformacao
    f_col,  #Force
    sep=",",
    x_scale=1,   # from mm to m
    f_scale=1e+3,   #from kN to N
    window_length=21,
    polyorder=3,
    fit_range=None,
    x_unit="mm",
    f_unit="N",
    output_dir=None,
    show_plot=False
):

    csv_file = Path(csv_file)

    # --------------------------------------------------------
    # Ler dados
    # --------------------------------------------------------
    df = pd.read_csv(csv_file, sep=sep)

    if x_col not in df.columns:
        raise ValueError(f"Coluna '{x_col}' não encontrada em {csv_file.name}")
    if f_col not in df.columns:
        raise ValueError(f"Coluna '{f_col}' não encontrada em {csv_file.name}")

    df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
    df[f_col] = pd.to_numeric(df[f_col], errors="coerce")
    df = df.dropna(subset=[x_col, f_col]).copy()

    if len(df) < 5:
        raise ValueError(f"Poucos pontos válidos em {csv_file.name}")

    # --------------------------------------------------------
    # Aplicar escala / unidade
    # --------------------------------------------------------
    x = df[x_col].to_numpy(dtype=float) * x_scale
    F = df[f_col].to_numpy(dtype=float) * f_scale

    # Ordenar por x
    sort_idx = np.argsort(x)
    x = x[sort_idx]
    F = F[sort_idx]

    # Remover pontos repetidos de x, se existirem
    unique_mask = np.concatenate(([True], np.diff(x) != 0))
    x = x[unique_mask]
    F = F[unique_mask]

    if len(x) < 5:
        raise ValueError(f"Poucos pontos únicos em x após limpeza em {csv_file.name}")

    # --------------------------------------------------------
    # Smooth
    # --------------------------------------------------------
    wl = adjust_savgol_window(len(x), window_length, polyorder)
    F_smooth = savgol_filter(F, window_length=wl, polyorder=polyorder)

    # --------------------------------------------------------
    # k local
    # --------------------------------------------------------
    k_local = np.gradient(F_smooth, x)

    # --------------------------------------------------------
    # Ajuste linear
    # --------------------------------------------------------
    if fit_range is None:
        fit_mask = np.ones_like(x, dtype=bool)
        fit_label = "faixa inteira"
    else:
        x_min, x_max = fit_range
        fit_mask = (x >= x_min) & (x <= x_max)
        fit_label = f"{x_min:.4g} a {x_max:.4g} {x_unit}"

    if np.sum(fit_mask) < 2:
        raise ValueError(
            f"Faixa de ajuste inválida em {csv_file.name}. "
            f"Poucos pontos dentro de fit_range={fit_range}"
        )

    fit = linregress(x[fit_mask], F_smooth[fit_mask])
    k_linear = fit.slope
    intercept = fit.intercept
    r_squared = fit.rvalue ** 2

    F_fit = k_linear * x + intercept

    # --------------------------------------------------------
    # DataFrame de saída
    # --------------------------------------------------------
    df_out = pd.DataFrame({
        "x": x,
        "force_raw": F,
        "force_smooth": F_smooth,
        "k_local": k_local,
        "force_linear_fit": F_fit,
        "used_for_fit": fit_mask
    })

    # --------------------------------------------------------
    # Estatísticas
    # --------------------------------------------------------
    k_local_fit = k_local[fit_mask]

    summary = {
        "file_name": csv_file.name,
        "n_points": len(x),
        "window_length": wl,
        "polyorder": polyorder,
        "fit_range": fit_label,
        "x_min": float(np.min(x)),
        "x_max": float(np.max(x)),
        "F_min": float(np.min(F)),
        "F_max": float(np.max(F)),
        "k_linear": float(k_linear),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "k_local_mean_all": float(np.mean(k_local)),
        "k_local_min_all": float(np.min(k_local)),
        "k_local_max_all": float(np.max(k_local)),
        "k_local_mean_fit": float(np.mean(k_local_fit)),
        "k_local_min_fit": float(np.min(k_local_fit)),
        "k_local_max_fit": float(np.max(k_local_fit)),
        "x_unit": x_unit,
        "f_unit": f_unit,
        "k_unit": f"{f_unit}/{x_unit}"
    }

    # --------------------------------------------------------
    # Saídas
    # --------------------------------------------------------
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        stem = csv_file.stem

        # Salvar csv processado
        df_out.to_csv(output_dir / f"{stem}_processed.csv", index=False)

        # Plot 1 - Força x deformação
        fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
        ax.plot(x, F, "o", markersize=4, label="Raw data")
        ax.plot(x, F_smooth, "-", linewidth=2, label="Smoothed curve")
        ax.plot(
            x, F_fit, "--", linewidth=2,
            label=f"Linear fit: k = {k_linear:.3f} {f_unit}/{x_unit}\nR² = {r_squared:.4f}"
        )

        if fit_range is not None:
            ax.axvspan(x[fit_mask].min(), x[fit_mask].max(), alpha=0.15, label="Fit range")

        ax.set_xlabel(f"Deformation [{x_unit}]")
        ax.set_ylabel(f"Force [{f_unit}]")
        ax.set_title(stem)
        ax.grid(True)
        ax.legend()
        fig.savefig(output_dir / f"{stem}_force_vs_deformation.png", dpi=300)
        if show_plot:
            plt.show()
        plt.close(fig)

        # Plot 2 - k local
        fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
        ax.plot(x, k_local, "-", linewidth=2, label="Local stiffness k(x)=dF/dx")
        ax.axhline(
            np.mean(k_local_fit),
            linestyle="--",
            linewidth=2,
            label=f"Mean k in fit range = {np.mean(k_local_fit):.3f} {f_unit}/{x_unit}"
        )

        if fit_range is not None:
            ax.axvspan(x[fit_mask].min(), x[fit_mask].max(), alpha=0.15, label="Fit range")

        ax.set_xlabel(f"Deformation [{x_unit}]")
        ax.set_ylabel(f"k [{f_unit}/{x_unit}]")
        ax.set_title(f"{stem} - Local stiffness")
        ax.grid(True)
        ax.legend()
        fig.savefig(output_dir / f"{stem}_k_local.png", dpi=300)
        if show_plot:
            plt.show()
        plt.close(fig)

    return summary, df_out


# ============================================================
# PROCESSAR TODOS OS CSVs DE UMA PASTA
# ============================================================
def process_folder(
    input_dir,
    output_dir,
    x_col,
    f_col,
    sep=",",
    x_scale=1.0,
    f_scale=1e+3,
    window_length=21,
    polyorder=3,
    fit_range=None,
    x_unit="m",
    f_unit="N",
    show_plot=False
):
    """
    Processa todos os arquivos .csv em uma pasta.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"Nenhum arquivo .csv encontrado em: {input_dir}")

    summary_list = []

    for csv_file in csv_files:
        try:
            print(f"Processando: {csv_file.name}")
            summary, _ = process_curve(
                csv_file=csv_file,
                x_col=x_col,
                f_col=f_col,
                sep=sep,
                x_scale=x_scale,
                f_scale=f_scale,
                window_length=window_length,
                polyorder=polyorder,
                fit_range=fit_range,
                x_unit=x_unit,
                f_unit=f_unit,
                output_dir=output_dir,
                show_plot=show_plot
            )
            summary_list.append(summary)

        except Exception as e:
            print(f"Erro em {csv_file.name}: {e}")

    if not summary_list:
        raise RuntimeError("Nenhum arquivo foi processado com sucesso.")

    df_summary = pd.DataFrame(summary_list)
    df_summary.to_csv(output_dir / "summary_results.csv", index=False)

    print("\nProcessamento concluído.")
    print(f"Resumo salvo em: {output_dir / 'summary_results.csv'}")

    return df_summary


# ============================================================
# USING
# ============================================================
if __name__ == "__main__":

    # Pasta onde estão seus csvs
    input_folder = r"C:\Users\natalia.ghisi\Desktop\PSRC\Dawn-Project\Accelerator\tensile_tests"

    # Pasta onde os resultados serão salvos
    output_folder = r"C:\Users\natalia.ghisi\Desktop\PSRC\Dawn-Project\Accelerator\results"

    # Nomes das colunas no seu CSV
    x_column = "Displacement"
    f_column = "Force"


    df_summary = process_folder(
        input_dir=input_folder,
        output_dir=output_folder,
        x_col=x_column,
        f_col=f_column,
        sep=",",
        x_scale=1,          #mm
        f_scale=1e+3,       # kN -> N
        window_length=21,
        polyorder=3,
        fit_range=(5, 45),   # ajuste linear entre 5 mm e 45 mm
        x_unit="mm",
        f_unit="N",
        show_plot=True
    )

    print("\nResumo final:")
    print(df_summary[[
        "file_name",
        "k_linear",
        "r_squared",
        "k_local_mean_fit",
        "k_local_min_fit",
        "k_local_max_fit"
    ]])