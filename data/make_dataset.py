import copy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from eval.golden_reuse import SOURCE_DIRS, Func

BLOCK_HEADER = "Existing functions that may help (reuse them if they fit):"


def module_path(path: str) -> str:
    """Return the dotted module of a repo-relative `.py` path.

    A leading `src/` or `lib/` is dropped and `pkg/__init__.py` gives `pkg`.
    """
    parts = path.removesuffix(".py").split("/")
    if len(parts) > 1 and parts[0] in SOURCE_DIRS:
        parts = parts[1:]
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


def _first_line(doc: str) -> str:
    return next((line.strip() for line in doc.splitlines() if line.strip()), "")


def reuse_block(funcs: list[Func]) -> str:
    """Return the header and one line per function, in the given (rank) order."""
    if not funcs:
        raise ValueError("reuse block needs at least one function")
    lines = [BLOCK_HEADER]
    for f in funcs:
        line = f"- `{module_path(f.path)}.{f.qualname}{f.signature[len(f.name) :]}`"
        if summary := _first_line(f.doc):
            line += f": {summary}"
        lines.append(line)
    return "\n".join(lines)


def with_reuse_block(record: dict, funcs: list[Func]) -> dict:
    """Return a deep copy of `record` whose problem_statement ends with the reuse block."""
    new = copy.deepcopy(record)
    new["problem_statement"] = record["problem_statement"] + "\n\n" + reuse_block(funcs)
    return new


def write_subset(records: list[dict], out_dir: Path) -> None:
    """Write `out_dir/test.parquet`, one row per record, for `--subset <out_dir> --split test`.

    mini-swe-agent calls `datasets.load_dataset(path, split=split)` on the subset path
    (src/minisweagent/run/benchmarks/swebench.py lines 224 and 226 at v2.4.6), and `datasets`
    reads a folder holding `test.parquet` as its `test` split. Parquet and not JSONL, because
    pyarrow's JSON reader turns ISO-8601 strings such as `created_at` into timestamps and drops
    the UTC `Z`; parquet keeps the Arrow string types written here.
    """
    if not records:
        raise ValueError("no records to write")
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), out_dir / "test.parquet")
