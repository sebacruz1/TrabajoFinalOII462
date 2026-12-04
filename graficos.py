"""Genera los gráficos del trabajo a partir de los archivos de resultados/.

Uso (desde esta carpeta, después de correr main.py):
  python graficos.py

Guarda cuatro imágenes en graficos/:
  convergencia_sl.png       pérdida y gap de validación del SL por época
  convergencia_dagger.png   DAgger contra el SL de control, por pasos de gradiente
  experimento1_n10.png      gap en test con N = 10 (misma distribución que el entrenamiento)
  experimento2_tamanos.png  gap en test con N = 20 a 200 (generalización)
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # sólo guarda imágenes, no abre ventanas
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent / 'resultados'
FIG = Path(__file__).resolve().parent / 'graficos'
FIG.mkdir(exist_ok=True)

# Cada método tiene siempre el mismo color en todos los gráficos.
METODOS = ['Vecino cercano', 'SL (EGAT 2)', 'SL + pasos extra', 'DAgger (EGAT 2)']
NOMBRE = {'Vecino cercano': 'Vecino cercano', 'SL (EGAT 2)': 'SL',
          'SL + pasos extra': 'SL + pasos extra', 'DAgger (EGAT 2)': 'DAgger'}
COLOR = {'Vecino cercano': '#f2a600', 'SL (EGAT 2)': '#257de0',
         'SL + pasos extra': '#00b894', 'DAgger (EGAT 2)': '#f47230'}
TEXTO, TEXTO_2, GRILLA = '#191919', '#666666', '#e5e5e5'

plt.rcParams.update({
    'font.size': 11, 'text.color': TEXTO, 'axes.labelcolor': TEXTO_2,
    'xtick.color': TEXTO_2, 'ytick.color': TEXTO_2, 'axes.edgecolor': GRILLA,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRILLA, 'grid.linewidth': 1,
    'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 180,
})


def num(v, nd=1):
    """Número con coma decimal."""
    return f'{v:.{nd}f}'.replace('.', ',')


def linea(ax, x, y, color, label, marcadores=False, **kw):
    ax.plot(x, y, color=color, lw=2, label=label, marker='o' if marcadores else None, ms=5, **kw)


def convergencia_sl():
    h = pd.read_csv(RES / 'history_sl_long.csv')
    mejor = h.loc[h.val_gap.idxmin()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    linea(a, h.epoch, h.train_loss, TEXTO_2, 'Entrenamiento', ls='--')
    linea(a, h.epoch, h.val_loss, COLOR['SL (EGAT 2)'], 'Validación')
    a.set(title='Pérdida (entropía cruzada)', xlabel='Época')
    a.legend()
    linea(b, h.epoch, h.val_gap, COLOR['SL (EGAT 2)'], 'Gap de validación')
    b.axvline(mejor.epoch, color=TEXTO_2, lw=1, ls='--')
    b.annotate(f'mejor época: {int(mejor.epoch)} ({num(mejor.val_gap, 2)} %)', (mejor.epoch, mejor.val_gap),
               xytext=(8, 30), textcoords='offset points', color=TEXTO)
    b.set(title='Gap de validación (%)', xlabel='Época', ylim=(0, None))
    fig.suptitle('Convergencia del SL (EGAT 2 capas, N = 10)', x=0.01, ha='left', fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / 'convergencia_sl.png')
    plt.close(fig)


def convergencia_dagger():
    d = pd.read_csv(RES / 'history_dagger.csv')
    c = pd.read_csv(RES / 'history_sl_extra.csv')
    pasos_por_epoca = 32  # 2.000 instancias / lotes de 64
    c_pasos = c.epoch * pasos_por_epoca
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, titulo in [(a, 'val_gap', 'Gap de validación (%)'), (b, 'val_loss', 'Pérdida de validación')]:
        linea(ax, d.steps, d[col], COLOR['DAgger (EGAT 2)'], 'DAgger (un punto por iteración)', marcadores=True)
        linea(ax, c_pasos, c[col], COLOR['SL + pasos extra'], 'SL + pasos extra (sólo D0)')
        ax.set(title=titulo, xlabel='Pasos de gradiente desde el modelo SL', ylim=(0, None))
    a.legend()
    fig.suptitle('DAgger contra el SL de control', x=0.01, ha='left', fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / 'convergencia_dagger.png')
    plt.close(fig)


def etiquetas(ax, barras, valores, alturas=None):
    """Escribe el valor sobre cada barra (o sobre `alturas`, si hay barras de error)."""
    alturas = valores if alturas is None else alturas
    for r, v, y in zip(barras, valores, alturas):
        ax.annotate(num(v), (r.get_x() + r.get_width() / 2, y), xytext=(0, 3),
                    textcoords='offset points', ha='center', va='bottom', fontsize=9, color=TEXTO)


def experimento1(t):
    aleatorio = float(t.loc[(t.model == 'Aleatorio') & (t.n == 10), 'gap_mean'].iloc[0])
    t = t[(t.n == 10) & t.model.isin(METODOS)].set_index('model').loc[METODOS]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(len(METODOS))
    barras = ax.bar(x, t.gap_mean, width=0.6, color=[COLOR[m] for m in METODOS], edgecolor='white', linewidth=2)
    ax.errorbar(x, t.gap_mean, yerr=t.gap_std, fmt='none', ecolor=TEXTO_2, capsize=4, lw=1)
    etiquetas(ax, barras, t.gap_mean, t.gap_mean + t.gap_std)
    ax.set_xticks(list(x), [NOMBRE[m] for m in METODOS])
    ax.axhline(0, color=TEXTO_2, lw=1)
    ax.set(ylabel='Gap respecto al experto (%)', ylim=(None, (t.gap_mean + t.gap_std).max() * 1.15))
    ax.set_title('Experimento 1: test con N = 10 (media ± DE, 300 instancias)', loc='left', fontsize=13)
    fig.text(0.01, 0.01, f'Aleatorio (fuera de escala): {num(aleatorio)} %', color=TEXTO_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / 'experimento1_n10.png')
    plt.close(fig)


def experimento2(t):
    ns = sorted(n for n in t.n.unique() if n > 10)
    fig, ax = plt.subplots(figsize=(13, 5))
    ancho = 0.2
    for i, m in enumerate(METODOS):
        v = t[t.model == m].set_index('n').loc[ns, 'gap_mean']
        pos = [k + (i - 1.5) * ancho for k in range(len(ns))]
        barras = ax.bar(pos, v, width=ancho, color=COLOR[m], label=NOMBRE[m], edgecolor='white', linewidth=2)
        etiquetas(ax, barras, v)
    ax.set_xticks(range(len(ns)), [f'N = {n}' for n in ns])
    ax.axhline(0, color=TEXTO_2, lw=1)
    ax.set(ylabel='Gap respecto al experto (%)')
    ax.set_title('Experimento 2: generalización a instancias más grandes (modelos entrenados con N = 10)',
                 loc='left', fontsize=13)
    ax.legend(ncol=4, loc='upper left')
    fig.text(0.01, 0.01, 'Gap medio por instancia. Aleatorio queda fuera de escala. '
             'Desviaciones estándar en resultados/tabla_final_completa.csv.', color=TEXTO_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / 'experimento2_tamanos.png')
    plt.close(fig)


if __name__ == '__main__':
    tabla = pd.read_csv(RES / 'tabla_final_completa.csv')
    convergencia_sl()
    convergencia_dagger()
    experimento1(tabla)
    experimento2(tabla)
    print('gráficos guardados en', FIG)
