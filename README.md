# GammaScope

A real-time options analytics terminal in Python and Dash. It scores a stock watchlist on about 20 signals every 5 seconds, maps dealer gamma exposure strike by strike across four option expiries, reads Level 2 order-book pressure through the Questrade API, and uses a small local AI model to tag *why* a ticker is moving.

![GammaScope scanner](docs/scanner.jpg)
<sub>Screenshots use sample data from the included design preview.</sub>

## Features

- **Live scanner:** the watchlist is ranked by a pop score built from relative volume, order-book imbalance, distance to the high of day, 5-minute thrust and % change, with a separate *coil* score for tight, pressured setups.
- **"Why is it moving?" tags:** when a ticker lights up, a sentence-embedding model (all-MiniLM) running inside the app reads its latest headlines and tags the likely cause: earnings, guidance, analyst, deal, legal/regulatory, product/contract, capital or macro/sector.
- **Dealer pack:** per-strike gamma exposure across 4 expiries side by side, with net GEX, delta exposure, call/put volume, ATM implied volatility, the gamma "magnet" and the biggest wall.
- **Volume profile:** five days of volume at each price level, classed into heavy nodes, support/resistance and air pockets.
- **Candles:** real-time Questrade candles from 1m to 1D with VWAP, EMA 21, SMA 50, EMA 200, fair value gaps and swing points.
- **Options flow and discovery:** a board of cheap, actively traded contracts with IV-crush warnings, and market-wide gainers, losers and most active names.
- **Everything is logged** to CSV so signal thresholds can be backtested.

![Dealer pack](docs/dealer-pack.jpg)

## How it works

```
Questrade API ─┐                                ┌─> Dash dashboard
Yahoo Finance ─┼─> pollers (threads) ─> scoring ┤
Finnhub news ──┘   stocks 5s · options 90s       └─> CSV logs ─> backtesting
                   movers/macro 60s
```

A single Python process. Background threads pull each data source on its own schedule and keep the latest state in memory, and the Dash front end reads that state every 5 seconds.

### Key decisions

- **Separate refresh rates.** Each ticker's option chains cost two requests per expiry across four expiries, so options refresh every 90 seconds while stock quotes refresh every 5. That keeps the scanner inside Questrade's rate limits.
- **Time-of-day relative volume.** Volume is compared with a minute-by-minute profile from the last five sessions, not a full-day average, so the morning doesn't always look quiet.
- **Single-use login tokens.** Questrade refresh tokens work once. The client saves each new token immediately and renews 60 seconds before expiry, behind a lock so parallel threads can't burn the same token.
- **Fail soft.** Every outside source (screeners, news, macro data) falls back to an empty panel instead of crashing the scanner.
- **Measured, not guessed.** Every AI tag is logged, and `why_eval.py` scores the tags against hand-labeled headlines.
- **Honest model.** Gamma exposure uses the standard simplified assumption about dealer positioning, so the sign and the location of the walls are the signal, not the exact dollar figures.

![Candles with VWAP and EMA](docs/candles.jpg)

## Try it without an account

The design preview runs the full interface on sample data, with no Questrade login or API keys:

```
pip install dash plotly pandas numpy
python preview_gammascope.py
```

It opens at http://127.0.0.1:8060. On Windows you can double-click `Start_Preview.bat` instead.

## Run the live version

You need a Questrade account with API access, and optionally a free [Finnhub](https://finnhub.io) key for news.

```
pip install -r requirements.txt
setx QUESTRADE_REFRESH_TOKEN "your-refresh-token"
setx FINNHUB_API_KEY "your-finnhub-key"
```

Open a new terminal (so the variables load), then run:

```
python questrade_scanner_v2.py
```

It opens at http://127.0.0.1:8050. Keys are read from environment variables and never stored in the code. On the first run the news tagger downloads its model (about 90 MB) once.

## The AI tagger on its own

```
python why_demo.py          # sample headlines, scored against known answers
python why_demo.py --live   # today's real headlines from Finnhub
python why_eval.py label    # hand-label logged headlines
python why_eval.py report   # accuracy, per-category results, common mix-ups
```

## Files

| File | What it is |
|---|---|
| `questrade_scanner_v2.py` | The live scanner |
| `why_tagger.py` | Headline fetching and AI catalyst tagging |
| `why_demo.py` · `why_eval.py` | Tagger demo and accuracy evaluation |
| `preview_gammascope.py` · `Start_Preview.bat` | Design preview with sample data |

## Tech

Python · Dash · Plotly · pandas · NumPy · Questrade REST API · yfinance · Finnhub API · fastembed (all-MiniLM-L6-v2)

*Personal project for research and learning. Not financial advice.*
