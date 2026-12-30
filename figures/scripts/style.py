'''
Shared settings for the figures of the paper.

The scripts in this folder redraw figures that already appear in the notebooks,
in a format that suits the paper: one color per series, readable fonts at page width,
axes in percent, and no title inside the figure (the paper adds its own caption).
The data and the calculations are the same as in the notebooks.

Run from the project root, after the data pipeline:
    python figures/scripts/nb04_figures.py
    python figures/scripts/nb05_figures.py
'''

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / 'data' / 'filtered'
FIGURES = ROOT / 'figures'

BLUE = '#1f77b4'
ORANGE = '#ff7f0e'

# --- Page width of the paper, in inches: fonts keep their real size in the PDF ---
WIDTH = 6.3

rcParams['font.family'] = 'Times New Roman'
rcParams['mathtext.fontset'] = 'stix'
rcParams['font.size'] = 10
rcParams['axes.titlesize'] = 10
rcParams['axes.labelsize'] = 10
rcParams['xtick.labelsize'] = 9
rcParams['ytick.labelsize'] = 9
rcParams['legend.fontsize'] = 9
rcParams['grid.linewidth'] = .5
rcParams['axes.linewidth'] = .6


def save_figure(fig: plt.Figure, name: str) -> None:
    '''
    Saves a figure as a PNG file in the 'figures' folder, and closes it.
    '''
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    plt.close(fig)
    print(f'saved {name}.png')
