from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


def _normalize_records_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        records = payload["records"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("JSON file is not a tabular list or an object with a 'records' list.")

    normalized: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("JSON tabular records must be objects.")
        normalized.append(record)
    return normalized


def _is_sqlite(path: Path) -> bool:
    return path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}


def _read_with_encoding_fallback(path: Path) -> str:
    """Read a file trying multiple encodings before falling back to replace mode."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except (UnicodeDecodeError, ValueError):
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _read_csv_with_encoding_fallback(path: Path) -> pd.DataFrame:
    """Read a CSV with encoding fallback."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except (UnicodeDecodeError, ValueError):
            continue
    return pd.read_csv(path, encoding="utf-8", encoding_errors="replace")


def load_tabular_dataframe(path: Path, *, table_name: str | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _read_csv_with_encoding_fallback(path)
    if suffix == ".json":
        payload = json.loads(_read_with_encoding_fallback(path))
        return pd.DataFrame(_normalize_records_payload(payload))
    if _is_sqlite(path):
        uri = f"file:{path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            if table_name is None:
                # Pick the first user table
                tables = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                if not tables:
                    raise ValueError(f"No tables found in {path}")
                table_name = tables[0][0]
            return pd.read_sql_query(f"SELECT * FROM [{table_name}]", conn)
        finally:
            conn.close()
    raise ValueError(f"Unsupported tabular file type: {path.suffix}")


def _list_sqlite_tables(path: Path) -> list[str]:
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [row[0] for row in rows]
    finally:
        conn.close()


def profile_tabular_file(
    path: Path, *, max_columns: int = 20, max_example_values: int = 5, table_name: str | None = None,
) -> dict[str, Any]:
    if _is_sqlite(path) and table_name is None:
        # Profile all tables in the database
        tables = _list_sqlite_tables(path)
        all_profiles: list[dict[str, Any]] = []
        for tbl in tables:
            prof = profile_tabular_file(
                path, max_columns=max_columns, max_example_values=max_example_values, table_name=tbl,
            )
            prof["table_name"] = tbl
            all_profiles.append(prof)
        return {
            "path": str(path),
            "type": "sqlite",
            "table_count": len(tables),
            "tables": all_profiles,
        }

    dataframe = load_tabular_dataframe(path, table_name=table_name)
    row_count = int(len(dataframe))

    profile_columns: list[dict[str, Any]] = []
    for column_name in list(dataframe.columns)[:max_columns]:
        series = dataframe[column_name]
        non_null = series.dropna()
        sample_values = [str(value) for value in non_null.head(max_example_values).tolist()]
        distinct_count: int | None
        try:
            distinct_count = int(non_null.nunique(dropna=True))
        except TypeError:
            distinct_count = None
        profile_columns.append(
            {
                "name": str(column_name),
                "dtype": str(series.dtype),
                "null_count": int(series.isna().sum()),
                "distinct_count": distinct_count,
                "sample_values": sample_values,
            }
        )

    return {
        "path": str(path),
        "row_count": row_count,
        "column_count": int(len(dataframe.columns)),
        "columns": profile_columns,
        "truncated_columns": len(dataframe.columns) > max_columns,
    }


def query_tabular_file(path: Path, sql: str, *, limit: int = 200, table_name: str | None = None) -> dict[str, Any]:
    normalized_sql = sql.lstrip().lower()
    if not normalized_sql.startswith(("select", "with")):
        raise ValueError("Only SELECT and WITH queries are allowed.")

    if _is_sqlite(path):
        # For SQLite files, query directly — all tables are available by name
        uri = f"file:{path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            cursor = conn.execute(sql)
            columns = [item[0] for item in cursor.description or []]
            result = cursor.fetchmany(limit + 1)
        finally:
            conn.close()
    else:
        dataframe = load_tabular_dataframe(path, table_name=table_name)
        connection = duckdb.connect(database=":memory:")
        try:
            connection.register("t", dataframe)
            cursor = connection.execute(sql)
            result = cursor.fetchmany(limit + 1)
            columns = [item[0] for item in cursor.description or []]
        finally:
            connection.close()

    truncated = len(result) > limit
    limited_rows = result[:limit]
    return {
        "path": str(path),
        "columns": columns,
        "rows": [list(row) for row in limited_rows],
        "row_count": len(limited_rows),
        "truncated": truncated,
    }
