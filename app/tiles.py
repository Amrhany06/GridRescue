"""A US tile-grid map (one square per state) drawn with HTML, so it needs no map files or internet."""
import pandas as pd
import streamlit as st

from app import theme

GRID = {  # state: (row, column)
    'AK': (0, 0), 'ME': (0, 11),
    'VT': (1, 10), 'NH': (1, 11),
    'WA': (2, 1), 'ID': (2, 2), 'MT': (2, 3), 'ND': (2, 4), 'MN': (2, 5), 'IL': (2, 6), 'WI': (2, 7), 'MI': (2, 8),
    'NY': (2, 9), 'RI': (2, 10), 'MA': (2, 11),
    'OR': (3, 1), 'NV': (3, 2), 'WY': (3, 3), 'SD': (3, 4), 'IA': (3, 5), 'IN': (3, 6), 'OH': (3, 7), 'PA': (3, 8),
    'NJ': (3, 9), 'CT': (3, 10),
    'CA': (4, 1), 'UT': (4, 2), 'CO': (4, 3), 'NE': (4, 4), 'MO': (4, 5), 'KY': (4, 6), 'WV': (4, 7), 'VA': (4, 8),
    'MD': (4, 9), 'DE': (4, 10),
    'AZ': (5, 2), 'NM': (5, 3), 'KS': (5, 4), 'AR': (5, 5), 'TN': (5, 6), 'NC': (5, 7), 'SC': (5, 8), 'DC': (5, 9),
    'OK': (6, 4), 'LA': (6, 5), 'MS': (6, 6), 'AL': (6, 7), 'GA': (6, 8),
    'HI': (7, 0), 'TX': (7, 4), 'FL': (7, 9), 'PR': (7, 11),
}
BINS = [(0, 2.5, '#1E3A5F', theme.TEXT), (2.5, 4, '#1D5F95', theme.TEXT), (4, 6, '#2F8FD0', '#0B1220'),
        (6, 10, '#5CC8F5', '#0B1220'), (10, float('inf'), '#B9EBFF', '#0B1220')]
HELD_OUT = {'NY', 'IA', 'MS', 'ID'}


def colour(value):
    if pd.isna(value):
        return theme.BORDER, theme.MUTED
    return next((bg, fg) for low, high, bg, fg in BINS if low <= value < high)


def tile_map(states, column='ap_lift', min_rows=10_000):
    cells = []
    for code, (row, col) in GRID.items():
        value = states[column].get(code) if code in states.index and states.rows.get(code, 0) >= min_rows else None
        bg, fg = colour(value)
        ring = f'box-shadow: inset 0 0 0 2px {theme.WATCH};' if code in HELD_OUT else ''
        label = f'{value:.1f}x' if value is not None else '–'
        title = f'{code}: {label} better than guessing' + (' (never seen in training)' if code in HELD_OUT else '')
        cells.append(f'<div class="gr-tile" title="{title}" aria-label="{title}" '
                     f'style="grid-row:{row + 1};grid-column:{col + 1};background:{bg};color:{fg};{ring}">'
                     f'{code}<small>{label}</small></div>')
    st.markdown(f'<div class="gr-tiles" role="img" aria-label="US states coloured by how much better than '
                f'guessing the model is">{"".join(cells)}</div>', unsafe_allow_html=True)
    theme.legend([(f'{lo:g}-{hi:g}x' if hi != float('inf') else f'{lo:g}x+', bg) for lo, hi, bg, _ in BINS]
                 + [('never seen in training (yellow ring)', theme.WATCH)])
