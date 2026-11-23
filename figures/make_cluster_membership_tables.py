import os
import argparse
import numpy as np
import pandas as pd
import h5py

import matplotlib
matplotlib.use('Agg')
import matplotlib.pylab as plt

# Tables of each event's membership probabilities in the (M_tot, q) clusters, read from the hdf5 file
# saved by cluster_membership_2D.ipynb. Writes a browsable table (cluster_membership_2D_browse.html)
# linking to the figures made by plot_reweighted_posteriors.py.
# Run from the figures/ directory, e.g.
#   python make_cluster_membership_tables.py ../output/cluster_membership_2D_<run_name>.h5
parser = argparse.ArgumentParser()
parser.add_argument("results_file", type=str)
args = parser.parse_args()


def load_results(filename):

    """
    Helper function to load cluster membership results saved by `cluster_membership_2D.ipynb`

    Parameters
    ----------
    filename : str
        Path to hdf5 file

    Returns
    -------
    results : dict
        Nested dictionary, results[event][model][key], with keys 'prob', 'prob_draws',
        'm1', 'm2', 'z', 'Xeff', 'Mtot', and 'q'
    event_medians : dict
        For each event, dictionary with original posterior medians 'Mtot_med' and 'q_med'
    """

    results = {}
    event_medians = {}
    with h5py.File(filename, 'r') as f:
        for event in f:

            event_medians[event] = {}
            event_medians[event]['Mtot_med'] = f[event].attrs['Mtot_med']
            event_medians[event]['q_med'] = f[event].attrs['q_med']

            results[event] = {}
            for model in f[event]:
                results[event][model] = {}
                for key in f[event][model]:
                    results[event][model][key] = f[event][model][key][()]

    return results, event_medians


def cell_color(prob):

    """
    Helper function to return background and text colors for a probability cell

    Parameters
    ----------
    prob : float
        Probability shown in the cell

    Returns
    -------
    bg_color : str
        Background color, as an html rgb string
    text_color : str
        Text color, white on dark backgrounds and black otherwise
    """

    r, g, b, _ = cmap_table(prob)
    bg_color = 'rgb(%d,%d,%d)' % (255*r, 255*g, 255*b)
    if prob > 0.6:
        text_color = 'white'
    else:
        text_color = 'black'
    return bg_color, text_color


results, event_medians = load_results(args.results_file)
events = list(results.keys())

# Probability columns: every model except 'full', which has probability one by construction.
# Order clusters as T1-T3, M1-M3, followed by 'none'
prob_cols = ['T1', 'T2', 'T3', 'M1', 'M2', 'M3', 'none']

# Build table of membership probabilities, one row per event
table = pd.DataFrame(index=events, columns=['Mtot (med)', 'q (med)'] + prob_cols, dtype=float)
table.index.name = 'event'
for event in events:
    table.loc[event, 'Mtot (med)'] = event_medians[event]['Mtot_med']
    table.loc[event, 'q (med)'] = event_medians[event]['q_med']
    for model in prob_cols:
        table.loc[event, model] = results[event][model]['prob']

# Sort by median total mass
table = table.sort_values('Mtot (med)')

# Figures made by `plot_reweighted_posteriors.py`. Link every one that exists on disk
outdir = 'reweighted-posteriors/'
figure_files = {}
for event in events:
    for model in ['full'] + prob_cols:
        filename = outdir + f'{event}__{model}.png'
        if os.path.exists(filename):
            figure_files[(event, model)] = filename

# Browsable table: click an event name for its full-population figure, or a bold cell for that model's figure
cmap_table = plt.get_cmap('Blues')

# Header row
header = '<tr><th>event</th><th>Mtot (med)</th><th>q (med)</th>'
for model in prob_cols:
    header += f'<th>{model}</th>'
header += '</tr>'

# One row per event. Cells with a figure carry its path in `data-img`, which the script below displays on click
rows = []
for event in table.index:

    # Event name (linked to its full-population figure) and posterior medians
    cells = []
    cells.append(f'<td class="ev" data-img="{figure_files[(event, "full")]}">{event}</td>')
    cells.append(f'<td>{table.loc[event, "Mtot (med)"]:.1f}</td>')
    cells.append(f'<td>{table.loc[event, "q (med)"]:.2f}</td>')

    # Shaded probability cells, linked to a figure if one exists
    for model in prob_cols:
        prob = table.loc[event, model]
        bg_color, text_color = cell_color(prob)
        style = f'style="background:{bg_color};color:{text_color}"'
        if (event, model) in figure_files:
            cells.append(f'<td class="link" data-img="{figure_files[(event, model)]}" {style}>{prob:.3f}</td>')
        else:
            cells.append(f'<td {style}>{prob:.3f}</td>')

    rows.append('<tr>' + ''.join(cells) + '</tr>')

# Full page: table on the left, figure pane on the right, with click-to-show and click-to-sort scripts
page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Cluster membership</title>
<style>
body {{ font-family: sans-serif; font-size: 13px; margin: 0; }}
#tbl {{ width: 50%; height: 100vh; overflow-y: auto; }}
#pane {{ position: fixed; top: 0; right: 0; width: 50%; height: 100vh; display: flex; align-items: center; justify-content: center; }}
#pane img {{ max-width: 95%; max-height: 95%; }}
table {{ border-collapse: collapse; margin: 8px; }}
th {{ position: sticky; top: 0; background: #eee; }}
td, th {{ padding: 2px 8px; text-align: right; border-bottom: 1px solid #ddd; }}
td.ev, td.link {{ cursor: pointer; }}
td.ev {{ text-align: left; text-decoration: underline; }}
td.link {{ font-weight: bold; }}
td.selected {{ outline: 2px solid red; }}
th {{ cursor: pointer; }}
th::after {{ content: attr(data-arrow); }}
</style></head>
<body>
<div id="tbl"><table><thead>{header}</thead><tbody>{''.join(rows)}</tbody></table></div>
<div id="pane"><p>Click an event name or a bold cell</p></div>
<script>
document.querySelectorAll('td[data-img]').forEach(td => td.addEventListener('click', () => {{
    document.querySelectorAll('td.selected').forEach(s => s.classList.remove('selected'));
    td.classList.add('selected');
    document.getElementById('pane').innerHTML = '<img src="' + td.dataset.img + '">';
}}));
let sortCol = -1, sortAsc = true;
document.querySelectorAll('th').forEach((th, col) => th.addEventListener('click', () => {{
    sortAsc = (col === sortCol) ? !sortAsc : (col === 0);
    sortCol = col;
    const tbody = document.querySelector('tbody');
    const rows = Array.from(tbody.rows);
    rows.sort((a, b) => {{
        const x = a.cells[col].textContent, y = b.cells[col].textContent;
        const cmp = (col === 0) ? x.localeCompare(y) : parseFloat(x) - parseFloat(y);
        return sortAsc ? cmp : -cmp;
    }});
    rows.forEach(r => tbody.appendChild(r));
    document.querySelectorAll('th').forEach(h => h.dataset.arrow = '');
    th.dataset.arrow = sortAsc ? ' ▲' : ' ▼';
}}));
</script>
</body></html>"""

# Save next to `reweighted-posteriors/`, since figure paths are relative
with open('cluster_membership_2D_browse.html', 'w') as f:
    f.write(page)
