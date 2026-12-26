"""Write Tableau extracts (.hyper), which Tableau Desktop Public Edition requires.

An extract contains the data itself. Git ignores these files, like the CSV files.
"""

from pathlib import Path

import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype
from tableauhyperapi import (
    Connection,
    CreateMode,
    HyperProcess,
    Inserter,
    SqlType,
    TableDefinition,
    TableName,
    Telemetry,
)

TABLE = TableName("Extract", "Extract")  # the name that the workbook refers to


def _column(name: str, values: pd.Series) -> TableDefinition.Column:
    if is_float_dtype(values):
        return TableDefinition.Column(name, SqlType.double())
    if is_integer_dtype(values):
        return TableDefinition.Column(name, SqlType.big_int())
    return TableDefinition.Column(name, SqlType.text())


def write_extracts(tables: dict[str, pd.DataFrame], folder: Path) -> list[Path]:
    """Write one ``<name>.hyper`` file per table and return the paths."""
    paths = []
    # An empty log_config keeps the engine from writing log files into the current folder.
    options = {"log_config": ""}
    with HyperProcess(Telemetry.DO_NOT_SEND_USAGE_DATA_TO_TABLEAU, parameters=options) as hyper:
        for name, table in tables.items():
            path = folder / f"{name}.hyper"
            definition = TableDefinition(TABLE, [_column(n, v) for n, v in table.items()])
            rows = zip(*(values.astype(object).tolist() for _, values in table.items()), strict=True)
            with Connection(hyper.endpoint, path, CreateMode.CREATE_AND_REPLACE) as connection:
                connection.catalog.create_schema("Extract")
                connection.catalog.create_table(definition)
                with Inserter(connection, definition) as inserter:
                    inserter.add_rows(rows)
                    inserter.execute()
            paths.append(path)
    return paths
