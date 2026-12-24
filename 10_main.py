"""Runs the notebook cells stored in files 01-08, in their original notebook order."""
import builtins
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_notebook():
    cells = {}
    folder = os.path.dirname(os.path.abspath(__file__))
    for path in glob.glob(os.path.join(folder, "0[1-8]_*.py")):
        with open(path, encoding="utf-8") as f:
            parts = re.split(r"^# %% cell (\d+)\n", f.read(), flags=re.M)
        for number, code in zip(parts[1::2], parts[2::2]):
            cells[int(number)] = (path, code)

    space = {"display": getattr(builtins, "display", print)}
    for number in sorted(cells):
        path, code = cells[number]
        exec(compile(code, f"{path} (cell {number})", "exec"), space)
        plt.close("all")
    return space


if __name__ == "__main__":
    run_notebook()
