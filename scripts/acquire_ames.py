"""Validate the journal's raw Ames files and download any missing copies."""
import csv
import hashlib
import io
import json
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.request import urlopen

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCE = "https://jse.amstat.org/v19n3/decock/"


def validate_sales(content):
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig")), delimiter="\t")
    columns = next(reader, [])
    rows = list(reader)
    if len(columns) != 82 or len(set(columns)) != 82 or len(rows) != 2930:
        raise ValueError("Expected 2,930 sales and 82 unique columns")
    if any(len(row) != len(columns) for row in rows):
        raise ValueError("Ames TSV contains a malformed row")
    positions = {name: columns.index(name) for name in
                 ("Order", "PID", "SalePrice", "Neighborhood", "Yr Sold")}
    prices = [int(row[positions["SalePrice"]]) for row in rows]
    years = sorted({int(row[positions["Yr Sold"]]) for row in rows})
    neighborhoods = {row[positions["Neighborhood"]].strip() for row in rows}
    orders = {int(row[positions["Order"]]) for row in rows}
    if min(prices) <= 0 or years != list(range(2006, 2011)):
        raise ValueError("Unexpected sale prices or sale years")
    if orders != set(range(1, 2931)) or len(neighborhoods) != 28 or "" in neighborhoods:
        raise ValueError("Unexpected order IDs or neighbourhood values")
    blanks, na_codes = Counter(), Counter()
    for row in rows:
        for name, value in zip(columns, row):
            if not value.strip():
                blanks[name] += 1
            elif value.strip() == "NA":
                na_codes[name] += 1
    return dict(rows=len(rows), columns=len(columns), target="SalePrice",
                currency="USD", grouping_column="Neighborhood",
                neighborhoods=len(neighborhoods), sale_years=years,
                price_range=[min(prices), max(prices)],
                unique_parcels=len({row[positions["PID"]] for row in rows}),
                blank_cells=dict(blanks), literal_na_cells=dict(na_codes))


def validate_dictionary(content):
    text = content.decode("cp1252")
    if any(field not in text for field in ("Neighborhood", "SalePrice", "Overall Qual")):
        raise ValueError("File does not look like the original Ames data dictionary")
    return {}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = RAW / "provenance.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    for name, validate in (("AmesHousing.txt", validate_sales),
                           ("DataDocumentation.txt", validate_dictionary)):
        path = RAW / name
        url = SOURCE + name
        existing = path.exists()
        if existing:
            content = path.read_bytes()
        else:
            with urlopen(url, timeout=30) as response:
                content = response.read()
        details = validate(content)
        checksum = hashlib.sha256(content).hexdigest()
        previous = records.get(name, {})
        if previous and previous["sha256"] != checksum:
            raise ValueError(f"{name} differs from its recorded SHA-256")
        if not existing:
            temporary = path.with_suffix(".part")
            temporary.write_bytes(content)
            temporary.replace(path)
        records[name] = dict(source_url=url, sha256=checksum, bytes=len(content),
                             downloaded_on=previous.get("downloaded_on") if existing
                             else date.today().isoformat(), **details)
        temporary_manifest = manifest.with_suffix(".part")
        temporary_manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        temporary_manifest.replace(manifest)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
