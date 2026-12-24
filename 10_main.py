"""Runs the notebook cells stored in files 01-08, in their original notebook order."""
import builtins
import glob
import os
import re
import warnings

import matplotlib


def run_notebook(show_graphs=False, graph_folder=None):
    if not show_graphs:
        matplotlib.use("Agg")  # no windows (used by the web app)
    import matplotlib.pyplot as plt

    folder = os.path.dirname(os.path.abspath(__file__))
    cells = {}
    for path in glob.glob(os.path.join(folder, "0[1-8]_*.py")):
        with open(path, encoding="utf-8") as f:
            parts = re.split(r"^# %% cell (\d+)\n", f.read(), flags=re.M)
        for number, code in zip(parts[1::2], parts[2::2]):
            cells[int(number)] = (path, code)

    if graph_folder:
        os.makedirs(graph_folder, exist_ok=True)

    original_show = plt.show
    current = {"cell": 0, "count": 0}

    def show(*args, **kwargs):
        # Save the open graphs, display them if asked, then close them.
        for figure_number in plt.get_fignums():
            current["count"] += 1
            if graph_folder:
                name = f"cell_{current['cell']:03d}_{current['count']}.png"
                plt.figure(figure_number).savefig(os.path.join(graph_folder, name), bbox_inches="tight")
        if show_graphs:
            original_show()
        plt.close("all")

    plt.show = show
    space = {"display": getattr(builtins, "display", print)}
    try:
        for number in sorted(cells):
            path, code = cells[number]
            current.update(cell=number, count=0)
            exec(compile(code, f"{path} (cell {number})", "exec"), space)
            show()
    finally:
        plt.show = original_show
    return space


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*non-interactive.*")
    graphs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")
    run_notebook(show_graphs=True, graph_folder=graphs)
    print("\nGraphs saved in:", graphs)