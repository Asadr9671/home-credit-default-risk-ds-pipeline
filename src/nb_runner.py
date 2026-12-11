"""Utility to execute Jupyter notebooks (.ipynb) and store rich cell outputs."""
from __future__ import annotations

import base64
import io
import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd


def execute_notebook(nb_path: Path, cwd: Path | None = None) -> nbformat.NotebookNode:
    """Execute all code cells in a .ipynb file in order and save outputs in-place."""
    nb = nbformat.read(nb_path, as_version=4)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    if cwd is not None:
        sys.path.insert(0, str(cwd))

    exec_count = 1
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue

        cell.outputs = []
        cell.execution_count = exec_count
        exec_count += 1

        captured_outputs: list[Any] = []
        stdout_buf = io.StringIO()

        def _custom_show(*args, **kwargs):
            fig_nums = plt.get_fignums()
            for fnum in fig_nums:
                fig = plt.figure(fnum)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                buf.seek(0)
                b64 = base64.b64encode(buf.read()).decode("utf-8")
                captured_outputs.append(
                    nbformat.v4.new_output(
                        output_type="display_data",
                        data={"image/png": b64, "text/plain": ["<Figure>"]},
                        metadata={},
                    )
                )
            plt.close("all")

        def _custom_display(*objs):
            for obj in objs:
                if isinstance(obj, pd.DataFrame):
                    html = obj.to_html(max_rows=30, max_cols=20, border=0)
                    txt = obj.to_string(max_rows=30, max_cols=20)
                    captured_outputs.append(
                        nbformat.v4.new_output(
                            output_type="display_data",
                            data={"text/html": html, "text/plain": txt},
                            metadata={},
                        )
                    )
                elif isinstance(obj, pd.Series):
                    txt = obj.to_string()
                    captured_outputs.append(
                        nbformat.v4.new_output(
                            output_type="display_data",
                            data={"text/plain": txt},
                            metadata={},
                        )
                    )
                else:
                    captured_outputs.append(
                        nbformat.v4.new_output(
                            output_type="display_data",
                            data={"text/plain": repr(obj)},
                            metadata={},
                        )
                    )

        plt.show = _custom_show
        namespace["display"] = _custom_display

        source = cell.source
        try:
            with redirect_stdout(stdout_buf):
                exec(compile(source, f"{nb_path.name}#cell_{idx}", "exec"), namespace)
        except Exception as exc:
            out_text = stdout_buf.getvalue()
            if out_text:
                cell.outputs.append(
                    nbformat.v4.new_output(output_type="stream", name="stdout", text=out_text)
                )
            tb = traceback.format_exc()
            cell.outputs.append(
                nbformat.v4.new_output(
                    output_type="error",
                    ename=type(exc).__name__,
                    evalue=str(exc),
                    traceback=tb.splitlines(),
                )
            )
            nbformat.write(nb, nb_path)
            raise RuntimeError(f"Error in {nb_path.name} cell {idx}:\n{tb}") from exc

        out_text = stdout_buf.getvalue()
        if out_text:
            cell.outputs.append(
                nbformat.v4.new_output(output_type="stream", name="stdout", text=out_text)
            )
        cell.outputs.extend(captured_outputs)

    nbformat.write(nb, nb_path)
    return nb
