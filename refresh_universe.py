

"""Refresh watchlist from S&P 500 and Nasdaq-100 tables."""

from pathlib import Path

from io import StringIO

from urllib.request import Request, urlopen

import pandas as pd

import re

SOURCES = {

    "S&P 500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",

    "Nasdaq-100": "https://en.wikipedia.org/wiki/Nasdaq-100",

}

HEADERS = {

    "User-Agent": "Mozilla/5.0 (compatible; StockScanner/1.0; research bot)"

}

def clean_symbol(value):

    symbol = str(value).strip().upper()

    symbol = symbol.replace(".", "-")

    if not re.fullmatch(r"[A-Z0-9-]{1,12}", symbol):

        return None

    return symbol

def main():

    all_symbols = set()

    for index_name, url in SOURCES.items():

        print(f"Downloading {index_name}...")

        request = Request(url, headers=HEADERS)

        with urlopen(request, timeout=30) as response:

            html = response.read()

        tables = pd.read_html(StringIO(html.decode("utf-8")))

        found = set()

        for table in tables:

            for column in table.columns:

                label = str(column).strip().lower()

                if label in {"symbol", "ticker", "ticker symbol"}:

                    found.update(

                        filter(

                            None,

                            (clean_symbol(x) for x in table[column].dropna())

                        )

                    )

        if not found:

            raise RuntimeError(

                f"Could not identify ticker column for {index_name}"

            )

        print(f"{index_name}: {len(found)} symbols")

        all_symbols.update(found)

    symbols = sorted(all_symbols)

    if len(symbols) < 450:

        raise RuntimeError(

            f"Only found {len(symbols)} symbols; refusing to overwrite watchlist"

        )

    Path("symbols.txt").write_text(

        "# Auto-refreshed S&P 500 + Nasdaq-100 universe\n"

        + "\n".join(symbols) + "\n",

        encoding="utf-8",

    )

    print(f"Successfully wrote {len(symbols)} symbols")

if __name__ == "__main__":

    main()
