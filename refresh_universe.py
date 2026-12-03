"""Refresh the watchlist from current S&P 500 and Nasdaq-100 constituent tables."""
from pathlib import Path
import pandas as pd
import re

SOURCES = {
    "S&P 500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "Nasdaq-100": "https://en.wikipedia.org/wiki/Nasdaq-100",
}

def clean_symbol(value):
    symbol = str(value).strip().upper()
    # Alpaca uses dash-form symbols for share classes (e.g. BRK-B).
    symbol = symbol.replace(".", "-")
    if not re.fullmatch(r"[A-Z0-9-]{1,12}", symbol):
        return None
    return symbol

def main():
    all_symbols = set()
    for index_name, url in SOURCES.items():
        tables = pd.read_html(url)
        found = set()
        for table in tables:
            for column in table.columns:
                label = str(column).strip().lower()
                if label in {"symbol", "ticker", "ticker symbol"}:
                    found.update(filter(None, (clean_symbol(x) for x in table[column].dropna())))
        if not found:
            raise RuntimeError(f"Could not identify ticker column for {index_name}; refusing to overwrite symbols.txt")
        print(f"{index_name}: {len(found)} symbols")
        all_symbols.update(found)

    symbols = sorted(all_symbols)
    if len(symbols) < 450:
        raise RuntimeError(f"Only found {len(symbols)} unique symbols; refusing to overwrite watchlist")
    Path("symbols.txt").write_text(
        "# Auto-refreshed S&P 500 + Nasdaq-100 universe; share classes normalized for Alpaca.\n"
        + "\n".join(symbols) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(symbols)} unique symbols to symbols.txt")

if __name__ == "__main__":
    main()
