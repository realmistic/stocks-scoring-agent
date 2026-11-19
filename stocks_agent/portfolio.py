"""Import and query dated Interactive Brokers PortfolioAnalyst snapshots."""

import argparse
from contextlib import closing
from datetime import datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3

from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_PDF_BYTES = 20 * 1024 * 1024
_PERIOD = re.compile(r"Analysis Period:\s*([A-Za-z]+ \d{1,2}, \d{4})\s*[-–]\s*([A-Za-z]+ \d{1,2}, \d{4})")
_HOLDING_DATE = re.compile(r"(LONG|SHORT) POSITIONS AS OF (\d{1,2}/\d{1,2}/\d{4})")
_ASSET = re.compile(r"(.+?) \(([A-Z]{3})\)")
_HEADERS = {
    "Open Position Summary": ("Quantity", "Close Price", "Value", "Cost Basis", "Unrealized P&L", "Base Value"),
    "Performance by Symbol": ("Avg Weight", "Return", "Contribution", "Unrealized P&L", "Realized P&L", "Open"),
    "Trade Summary": ("Quantity", "Average Price", "Proceeds", "Quantity", "Average Price", "Proceeds"),
}


def _decimal(value: str) -> str:
    value = value.replace(",", "").strip()
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError("Non-finite value in statement.")
    return format(number, "f")


def _read_snapshot(pages) -> dict:
    snapshot: dict = {"holdings": [], "performance": [], "trade_summary": []}
    period = None
    holding_date = None
    base_currency = None
    asset = currency = side = None
    sections_seen = set()
    for page in pages:
        if period is None:
            period = _PERIOD.search(page)
        lines = [re.split(r"\s{2,}", line.strip()) for line in page.splitlines() if line.strip()]
        if not lines:
            continue
        section = lines[0][0].removesuffix(" (Cont.)")
        if section == "Account Overview":
            for index, row in enumerate(lines[:-1]):
                if row[0] == "BASE CURRENCY":
                    base_currency = row[1] if len(row) > 1 else lines[index + 1][0]
            continue
        if section not in _HEADERS:
            continue
        if section == lines[0][0]:
            asset = currency = side = None
        in_table = False
        for row in lines[1:]:
            label = row[0]
            position_date = _HOLDING_DATE.fullmatch(label) if section == "Open Position Summary" else None
            if position_date:
                side, date = position_date.groups()
                if holding_date and date != holding_date:
                    raise ValueError("Position tables contain different valuation dates.")
                holding_date = date
                asset = currency = None
            elif row[:2] == ["Symbol", "Description"]:
                in_table = tuple(row[3:]) == _HEADERS[section]
                if in_table:
                    sections_seen.add(section)
                elif len(row) > 3:
                    raise ValueError(f"Unsupported {section} columns.")
            elif in_table and len(row) == 1:
                asset_and_currency = _ASSET.fullmatch(label)
                if asset_and_currency:
                    asset, currency = asset_and_currency.groups()
                elif label != "Total":
                    asset, currency = label, None
            elif (
                in_table and len(row) > 2 and not label.startswith("Total")
                and label != "PortfolioAnalyst" and asset != "Cash"
            ):
                if len(row) != 9 or not asset:
                    raise ValueError(f"Unexpected row in {section}.")
                symbol, description, sector, *values = row
                item = {"symbol": symbol, "description": description, "sector": sector, "asset": asset}
                if section == "Open Position Summary":
                    if not currency or not side:
                        raise ValueError("Missing position currency or side.")
                    fields = ("quantity", "close_price", "value", "cost_basis", "unrealized_pnl", "base_value")
                    item.update(zip(fields, map(_decimal, values)))
                    snapshot["holdings"].append(dict(item, currency=currency, side=side))
                elif section == "Performance by Symbol":
                    if values[5] not in ("Yes", "No"):
                        raise ValueError("Invalid Open field in Performance by Symbol.")
                    snapshot["performance"].append(dict(
                        item, unrealized_pnl=_decimal(values[3]), realized_pnl=_decimal(values[4]),
                        open=values[5] == "Yes",
                    ))
                else:
                    if not currency:
                        raise ValueError("Missing trade summary currency.")
                    fields = ("buy_quantity", "buy_average_price", "buy_proceeds",
                              "sell_quantity", "sell_average_price", "sell_proceeds")
                    item.update(zip(fields, map(_decimal, values)))
                    snapshot["trade_summary"].append(dict(item, currency=currency))

    if (
        not period or not holding_date or not base_currency or not re.fullmatch("[A-Z]{3}", base_currency)
        or "Open Position Summary" not in sections_seen or "Performance by Symbol" not in sections_seen
        or not snapshot["performance"]
    ):
        raise ValueError("Select an IBKR PortfolioAnalyst PDF with Open Position Summary and Performance by Symbol.")
    period_start, period_end = (
        datetime.strptime(date, "%B %d, %Y").date().isoformat() for date in period.groups()
    )
    as_of = datetime.strptime(holding_date, "%m/%d/%Y").date().isoformat()
    if period_start > period_end or as_of != period_end:
        raise ValueError("The position date must match the end of the report period.")
    return dict(snapshot, as_of=as_of, period_start=period_start, base_currency=base_currency)


def parse_ibkr_pdf(data: bytes) -> dict:
    """Read the sections used for positions, realized P&L, and trade totals."""
    if len(data) > MAX_PDF_BYTES or not data.startswith(b"%PDF-"):
        raise ValueError("Upload a PDF of 20 MB or less.")
    try:
        pdf = PdfReader(BytesIO(data))
        if pdf.is_encrypted:
            raise ValueError("Export an unencrypted PortfolioAnalyst PDF.")
        return _read_snapshot(page.extract_text(extraction_mode="layout") or "" for page in pdf.pages)
    except (InvalidOperation, PyPdfError, RecursionError):
        raise ValueError("Could not read the PortfolioAnalyst tables. Check the PDF and export format.") from None


def _database_path(path: str | Path | None) -> Path:
    return Path(path or os.getenv("PORTFOLIO_DB_PATH") or ".portfolio/portfolio.sqlite3").expanduser()


def import_ibkr_pdf(data: bytes, database: str | Path | None = None) -> str:
    """Atomically save a snapshot. Identical report data import only once."""
    snapshot = parse_ibkr_pdf(data)
    payload = json.dumps(snapshot, sort_keys=True, ensure_ascii=False)
    digest = sha256(payload.encode()).hexdigest()
    path = _database_path(database)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS snapshots ("
            "id INTEGER PRIMARY KEY, digest TEXT NOT NULL UNIQUE, as_of TEXT NOT NULL, payload TEXT NOT NULL)"
        )
        inserted = db.execute(
            "INSERT INTO snapshots (digest, as_of, payload) VALUES (?, ?, ?) ON CONFLICT(digest) DO NOTHING",
            (digest, snapshot["as_of"], payload),
        ).rowcount
    if not inserted:
        return f"Portfolio snapshot for {snapshot['as_of']} is already saved."
    return (
        f"Saved IBKR portfolio snapshot for {snapshot['as_of']}. "
        f"{len(snapshot['holdings'])} positions, {len(snapshot['performance'])} performance rows, "
        f"{len(snapshot['trade_summary'])} trade summary rows. Use /holdings or /pnl."
    )


def latest_snapshot(database: str | Path | None = None) -> dict | None:
    path = _database_path(database)
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)) as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'snapshots'").fetchone()
        if not table:
            return None
        row = db.execute("SELECT payload FROM snapshots ORDER BY as_of DESC, id DESC LIMIT 1").fetchone()
    return json.loads(row[0]) if row else None


def format_portfolio(view: str, database: str | Path | None = None) -> str:
    snapshot = latest_snapshot(database)
    if snapshot is None:
        return "No saved portfolio. Upload an IBKR PortfolioAnalyst PDF first."
    currency = snapshot["base_currency"]
    as_of = snapshot["as_of"]
    if view == "holdings":
        positions = sorted(snapshot["holdings"], key=lambda row: abs(Decimal(row["base_value"])), reverse=True)
        lines = [f"IBKR holdings as of {as_of} · {len(positions)} positions"]
        for row in positions:
            lines.append(
                f"{row['symbol']} {row['side'].lower()} · qty {row['quantity']} · "
                f"value {Decimal(row['base_value']):,.2f} {currency} · "
                f"unrealized {Decimal(row['unrealized_pnl']):+,.2f} {row['currency']}"
            )
    elif view == "pnl":
        performance = snapshot["performance"]
        lines = [f"IBKR performance by symbol · {snapshot['period_start']} to {as_of} · {currency}"]
        for field in ("realized_pnl", "unrealized_pnl"):
            label = field.split("_", 1)[0].capitalize()
            ranked = sorted(performance, key=lambda row: Decimal(row[field]), reverse=True)
            lines.append(f"\n{label} P&L · largest gains")
            lines.extend(f"{row['symbol']}  {Decimal(row[field]):+,.2f}"
                         for row in [row for row in ranked if Decimal(row[field]) > 0][:5])
            lines.append(f"{label} P&L · largest losses")
            lines.extend(f"{row['symbol']}  {Decimal(row[field]):+,.2f}"
                         for row in [row for row in reversed(ranked) if Decimal(row[field]) < 0][:5])
    else:
        raise ValueError("Choose holdings or pnl.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", help="Override PORTFOLIO_DB_PATH.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("import").add_argument("pdf", type=Path)
    commands.add_parser("holdings")
    commands.add_parser("pnl")
    args = parser.parse_args()
    try:
        if args.command == "import":
            with args.pdf.open("rb") as source:
                print(import_ibkr_pdf(source.read(MAX_PDF_BYTES + 1), args.db))
        else:
            print(format_portfolio(args.command, args.db))
    except (OSError, sqlite3.Error):
        parser.exit(1, "Could not read the PDF or access the portfolio database.\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
