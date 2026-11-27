"""Estilo de gráficos y guardado de figuras."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from IPython.display import display

from .paths import ROOT, OUT_FIG

AZUL = "#2F6F8F"
ROJO = "#C0504D"
GRIS = "#595959"

sns.set_theme(style="whitegrid", palette=[AZUL, ROJO, GRIS])
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titleweight": "bold",
})


def guardar_figura(fig, nombre: str) -> None:
    """Guarda fig en outputs/figures/<nombre>.png, la muestra una sola vez y la cierra."""
    ruta = OUT_FIG / f"{nombre}.png"
    fig.savefig(ruta)
    print("figura ->", ruta.relative_to(ROOT))
    display(fig)
    plt.close(fig)


def graficar_matrices_confusion(cm, titulo: str, nombre: str, ncols: int = 4) -> None:
    """Una matriz por fila de cm (indexada por algoritmo; columnas tn, fp, fn, tp sumadas).
    Cada celda muestra el conteo y el % de su fila (clase real)."""
    n = len(cm)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (alg, c) in zip(axes, cm.iterrows()):
        m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]]).astype(int)
        pct = m / m.sum(axis=1, keepdims=True)
        etiquetas = np.array([[f"{m[i, j]}\n({pct[i, j]:.0%})" for j in range(2)] for i in range(2)])
        sns.heatmap(pct, annot=etiquetas, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=["Vivo", "Fallecido"], yticklabels=["Vivo", "Fallecido"])
        ax.set_title(alg, fontsize=10)
        ax.set_xlabel("predicho")
        ax.set_ylabel("real")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(titulo)
    fig.tight_layout()
    guardar_figura(fig, nombre)
