"""Make the Tableau workbook portable after saving it in Tableau Desktop.

    python scripts/clean_workbook.py

Tableau Desktop saves full local paths and hashed author and computer IDs in the file. This
script replaces the paths with relative ones and removes the IDs. It changes nothing else,
and no other script calls it. Close the workbook in Tableau first.
"""

from telco_churn.workbook import WORKBOOK, portable


def main() -> int:
    before = WORKBOOK.read_bytes()
    try:
        after = portable(before.decode("utf-8")).encode("utf-8")
    except ValueError as error:
        print(f"{error}\nNothing changed.")
        return 1
    if after == before:
        print(f"{WORKBOOK.name} is already portable.")
    else:
        WORKBOOK.write_bytes(after)
        print(f"Cleaned the paths and IDs in {WORKBOOK.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
