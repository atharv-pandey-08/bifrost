"""Small helpers shared by the DuckDB steps."""

from pathlib import Path

import duckdb


def quoted(path: Path) -> str:
    """Put a path in single quotes for SQL. The paths are ours, not user input."""
    return "'" + str(path).replace("'", "''") + "'"


def scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    """Run a query that returns one number. An empty result counts as 0."""
    (value,) = con.execute(sql).fetchone()
    return int(value or 0)
