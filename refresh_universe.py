



"""Refresh S&P 500 and Nasdaq-100 stock watchlist."""

from pathlib import Path

from io import StringIO

from urllib.request import Request, urlopen

import pandas as pd

import re

SOURCES = {

    "S&P 500": {

        "url": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",

        "minimum": 450,

        "columns": ["symbol", "ticker", "ticker symbol"],

    },

    "Nasdaq-100": {

        "url": "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",

        "minimum": 90,

        "columns": ["ticker", "symbol", "ticker symbol"],

    },

}

HEADERS = {

    "User-Agent": "Mozilla/5.0 StockScanner/2.0"

}

def clean_symbol(value):

    symbol = str(value).strip().upper()

    symbol = symbol.replace(".", "-")

    if not re.fullmatch(r"[A-Z0-9-]{1,12}", symbol):

        return None

    return symbol

def download_tables(url):

    request = Request(url, headers=HEADERS)

    with urlopen(request, timeout=30) as response:

        html = response.read().decode("utf-8")

    return pd.read_html(StringIO(html))

def get_symbols(tables, accepted_columns):

    symbols = set()

    for table in tables:

        for column in table.columns:

            label = str(column).strip().lower()

            if label in accepted_columns:

                values = table[column].dropna()

                symbols.update(

                    filter(None, (clean_symbol(x) for x in values))

                )

    return symbols

def main():

    all_symbols = set()

    for index_name, config in SOURCES.items():

        print(f"Downloading {index_name}...")

        tables = download_tables(config["url"])

        found = get_symbols(

            tables,

            config["columns"]

        )

        if len(found) < config["minimum"]:

            raise RuntimeError(

                f"{index_name}: only found {len(found)} symbols. "

                "Watchlist was not changed."

            )

        print(f"{index_name}: {len(found)} symbols found")

        all_symbols.update(found)

    symbols = sorted(all_symbols)

    if len(symbols) < 450:

        raise RuntimeError(

            "Too few total symbols. Watchlist was not changed."

        )

    output = (

        "# Auto-refreshed S&P 500 + Nasdaq-100 universe\n"

        + "\n".join(symbols)

        + "\n"

    )

    Path("symbols.txt").write_text(

        output,

        encoding="utf-8"

    )

    print(f"SUCCESS: Saved {len(symbols)} unique symbols.")

if __name__ == "__main__":

    main()
