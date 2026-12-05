"""
DealerFlow-style Live Scanner v2 (Questrade)
--------------------------------------------
Column-based trading terminal layout:

  LEFT:  scanner table (the primary instrument), ranked by Pop Score
  RIGHT: tabs -> [Dealer Pack] multi-expiry GEX ladder + stats block
                 [Heatmap]      the treemap, demoted to secondary view
  TOP:   signal strip (coiling / hot / halted / neg-gamma)

NEW IN V2
  - 3-pack: per-strike GEX across the 3 nearest expiries side by side
    (disagreement between expiries is signal a single column can't show)
  - Stats block per expiry: NetGEX, DEX (delta notional), C/P vol,
    ATM IV, Magnet (gamma-weighted strike), Bias (crude approximation)
  - Score logging: every refresh appends all scores to scores_log.csv
    -> after 2 weeks you can BACKTEST whether coil/flow/pop actually
       predicted anything on your names. This is the feature that turns
       a dashboard into a testable system.

SETUP
  pip install requests yfinance plotly pandas dash
  export QUESTRADE_REFRESH_TOKEN="..."   (setx on Windows; first run only)
  python questrade_scanner_v2.py  ->  http://127.0.0.1:8050

IMPORTANT: do not run v1 and v2 at the same time — they share the
single-use refresh token and will lock each other out.

HONESTY NOTES
  - GEX/DEX use the standard naive dealer assumption (long calls /
    short puts). Regime sign + wall/magnet locations are the signal;
    exact dollar figures are approximate.
  - Bias is my simple recipe (C/P tilt + price vs magnet), NOT
    DealerFlow's proprietary score. Treat as a rough compass.
  - Options data refreshes every ~60-90s (3 expiries = 3x requests).
"""

import json
import os
import re
import threading
import time
from collections import deque
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import yfinance as yf
from dash import Dash, dcc, html, dash_table, callback_context
from dash.dependencies import Input, Output, State

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
DEFAULT_WATCHLIST = {
    "Mega Tech":   ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA"],
    "Semis":       ["AMD", "AVGO", "TSM", "MU", "ARM", "SMCI"],
    "Space":       ["RKLB", "ASTS", "LUNR"],
    "Quantum":     ["IONQ", "RGTI", "QBTS"],
    "GLP-1 / Bio": ["LLY", "NVO", "HIMS"],
    "Index ETFs":  ["SPY", "QQQ", "IWM"],
}
WATCHLIST_FILE = Path("watchlist.json")  # UI add/remove persists here
if WATCHLIST_FILE.exists():
    try:
        WATCHLIST = json.loads(WATCHLIST_FILE.read_text())
    except json.JSONDecodeError:
        WATCHLIST = {g: list(ts) for g, ts in DEFAULT_WATCHLIST.items()}
else:
    WATCHLIST = {g: list(ts) for g, ts in DEFAULT_WATCHLIST.items()}
TICKERS = [t for g in WATCHLIST.values() for t in g]
GROUP_OF = {t: g for g, ts in WATCHLIST.items() for t in ts}


def _save_watchlist():
    try:
        WATCHLIST_FILE.write_text(json.dumps(WATCHLIST, indent=1))
    except OSError:
        pass

POLL_SECONDS = 5
PROFILE_DAYS = 5
HOD_TIGHT = 0.003
IMBALANCE_EMA = 0.2
COIL_RANGE_PCT = 0.25
N_EXPIRIES = 4              # expiry columns in the dealer pack
OPTIONS_POLL_SECONDS = 90   # 4 expiries = 8x v1's requests; keep budget ~43%
LADDER_BAND = 0.15          # show strikes within 15% of spot (was 10%)
UNCHARTED_PAD = 5           # max gray 'uncharted' rows beyond charted range
CHEAP_MIN_ASK = 0.10        # cheap-options board: ignore penny junk below
CHEAP_MAX_ASK = 1.00        # ...and anything above this ask
CHEAP_MIN_VOL = 50          # must be actively trading TODAY
INDEX_PACK = ["SPY", "QQQ", "IWM"]  # side-by-side packs tab (front expiry)
INDEX_PACK_BAND = 0.03      # indices barely move; tight band keeps it dense
LOG_FILE = Path("scores_log.csv")   # every refresh appended here
TOKEN_FILE = Path.home() / ".questrade_tokens.json"
LOGIN_URL = "https://login.questrade.com/oauth2/token"

STRIKE_RE = re.compile(r"[CP](\d+(?:\.\d+)?)$")


# ----------------------------------------------------------------------
# QUESTRADE CLIENT — single-use refresh token rotation, thread-safe
# ----------------------------------------------------------------------
class Questrade:
    def __init__(self):
        self.access_token = None
        self.api_server = None
        self.expires_at = 0
        self.symbol_ids: dict[str, int] = {}
        self._lock = threading.Lock()
        self._authenticate()

    def _load_refresh_token(self) -> str:
        if TOKEN_FILE.exists():
            try:
                return json.loads(TOKEN_FILE.read_text())["refresh_token"]
            except (json.JSONDecodeError, KeyError):
                pass
        tok = os.environ.get("QUESTRADE_REFRESH_TOKEN", "").strip()
        if not tok:
            raise SystemExit(
                'No refresh token. Set it once: export '
                'QUESTRADE_REFRESH_TOKEN="..." (setx on Windows), rerun.'
            )
        return tok

    def _authenticate(self):
        refresh = self._load_refresh_token()
        r = requests.post(
            LOGIN_URL,
            data={"grant_type": "refresh_token", "refresh_token": refresh},
            timeout=15,
        )
        if r.status_code != 200:
            raise SystemExit(
                f"Questrade auth failed ({r.status_code}): {r.text}\n"
                "Tokens are SINGLE-USE. Generate a new one in App Hub, "
                "update QUESTRADE_REFRESH_TOKEN, delete "
                f"{TOKEN_FILE}, rerun. Also make sure only ONE copy of "
                "this script (v1 or v2) is running."
            )
        d = r.json()
        self.access_token = d["access_token"]
        self.api_server = d["api_server"]
        self.expires_at = time.time() + d.get("expires_in", 1800)
        TOKEN_FILE.write_text(json.dumps({"refresh_token": d["refresh_token"]}))
        try:
            TOKEN_FILE.chmod(0o600)
        except OSError:
            pass
        print(f"Authenticated. API server: {self.api_server}")

    def _headers(self):
        with self._lock:
            if time.time() > self.expires_at - 60:
                self._authenticate()
            return {"Authorization": f"Bearer {self.access_token}"}

    def _get(self, path: str, **params):
        r = requests.get(self.api_server + path, headers=self._headers(),
                         params=params, timeout=15)
        r.raise_for_status()
        return r.json()

    def resolve_symbols(self, tickers):
        for i in range(0, len(tickers), 20):
            batch = tickers[i:i + 20]
            for s in self._get("v1/symbols", names=",".join(batch)).get("symbols", []):
                self.symbol_ids[s["symbol"]] = s["symbolId"]
        missing = [t for t in tickers if t not in self.symbol_ids]
        if missing:
            print(f"  couldn't resolve: {missing}")

    def quotes(self):
        ids = ",".join(str(i) for i in self.symbol_ids.values())
        return self._get("v1/markets/quotes", ids=ids).get("quotes", [])

    def expiries(self, symbol_id: int, n: int) -> list[str]:
        chain = self._get(f"v1/symbols/{symbol_id}/options").get("optionChain", [])
        return [c["expiryDate"] for c in chain[:n]]

    def option_quotes(self, underlying_id: int, expiry: str, opt_type: str):
        r = requests.post(
            self.api_server + "v1/markets/quotes/options",
            headers=self._headers(),
            json={"filters": [{"optionType": opt_type,
                               "underlyingId": underlying_id,
                               "expiryDate": expiry}]},
            timeout=20,
        )
        r.raise_for_status()
        return r.json().get("optionQuotes", [])

    def candles(self, symbol_id: int, hours: int = 30,
                interval: str = "FiveMinutes") -> list[dict]:
        end = datetime.now().astimezone()
        start = end - timedelta(hours=hours)
        return self._get(
            f"v1/markets/candles/{symbol_id}",
            startTime=start.isoformat(timespec="seconds"),
            endTime=end.isoformat(timespec="seconds"),
            interval=interval,
        ).get("candles", [])


# ----------------------------------------------------------------------
# STARTUP: auth, symbols, volume profiles
# ----------------------------------------------------------------------
QT = Questrade()
QT.resolve_symbols(TICKERS)

print("Building 5-day volume profiles (one-time)...")
_hist = yf.download(TICKERS, period=f"{PROFILE_DAYS + 2}d", interval="1m",
                    group_by="ticker", auto_adjust=True, threads=True,
                    progress=False)
PROFILES: dict[str, pd.Series] = {}
ADV_DOLLARS: dict[str, float] = {}   # avg daily dollar volume per ticker
PRICE_PROFILE: dict[str, dict] = {}  # price level -> shares traded (5d + live)
PROFILE_STEP: dict[str, float] = {}  # bin width per ticker (~0.25% of price)
PREV_CLOSE: dict[str, float] = {}    # yesterday's close (gap% + true chg%)
for _t in TICKERS:
    try:
        _df = _hist[_t].dropna()
        _df = _df[_df.index.time >= dtime(9, 30)]
        _today = _df.index[-1].date()
        _past = _df[_df.index.date != _today]
        PROFILES[_t] = (
            _past.assign(minute=_past.index.time)
                 .groupby([_past.index.date, "minute"])["Volume"].sum()
                 .groupby(level=0).cumsum()
                 .groupby(level=1).mean()
        )
        ADV_DOLLARS[_t] = float((_past["Close"] * _past["Volume"])
                                .groupby(_past.index.date).sum().mean())
        _spot = float(_past["Close"].iloc[-1])
        PREV_CLOSE[_t] = _spot
        PROFILE_STEP[_t] = max(0.01, round(_spot * 0.0025, 2))
        _lvls = (_past["Close"] / PROFILE_STEP[_t]).round() * PROFILE_STEP[_t]
        PRICE_PROFILE[_t] = _past.groupby(_lvls)["Volume"].sum().to_dict()
    except (KeyError, IndexError):
        pass
print(f"Profiles ready for {len(PROFILES)} tickers.")

# rolling live state
price_hist: dict[str, deque] = {t: deque(maxlen=int(300 / POLL_SECONDS)) for t in TICKERS}
imbalance_ema: dict[str, float] = {t: 0.5 for t in TICKERS}
imbalance_hist: dict[str, deque] = {t: deque(maxlen=6) for t in TICKERS}
# ~6 samples at 5s = last ~30s of book pressure, for thinning detection
hod: dict[str, float] = {t: 0.0 for t in TICKERS}
prev_day_vol: dict[str, float] = {}   # for live volume-at-price deltas
vwap_num: dict[str, float] = {}       # VWAP fallback accumulators
vwap_den: dict[str, float] = {}
SHORT_INTEREST: dict[str, float | None] = {t: None for t in TICKERS}
OPTIONS_FLOW: dict[str, dict] = {}
EXPIRIES: dict[str, list[str]] = {}
IV_HISTORY: dict[str, list[float]] = {}  # rolling front-expiry ATM IV
IV_HIST_MAX = 30  # ~ a session's worth of samples at the options cadence
LADDER_BASELINE: dict[str, dict] = {}   # first ladder snapshot of the session
LADDER_LOG_FILE = Path("gex_ladder_log.csv")
LADDER_LOG_EVERY = 900                  # snapshot ladders to disk every 15 min
LADDER_LOG_STATE = {"last": 0.0}
CHEAP_STATE = {"rows": []}      # cheap-options board, rebuilt per cycle
MOVERS_STATE = {"rows": []}     # market-wide movers (Yahoo screener)
MOVERS_POLL_SECONDS = 60
MACRO_STATE = {"txt": ""}       # VIX + 10Y readout for the header


def _poll_macro():
    """Market weather: VIX (vol regime) + 10-year yield. 60s cadence."""
    while True:
        try:
            d = yf.download(["^VIX", "^TNX"], period="5d", interval="1d",
                            group_by="ticker", progress=False)
            vix = d["^VIX"]["Close"].dropna()
            tnx = d["^TNX"]["Close"].dropna()
            v, vprev = float(vix.iloc[-1]), float(vix.iloc[-2])
            regime = ("calm" if v < 14 else "normal" if v < 18
                      else "elevated" if v < 25 else "FEAR")
            y = float(tnx.iloc[-1]) / 10  # ^TNX quotes yield x10
            MACRO_STATE["txt"] = (f"VIX {v:.1f} ({v - vprev:+.1f}, {regime})"
                                  f" · 10Y {y:.2f}%")
        except Exception:
            pass
        time.sleep(60)



def _fetch_short_interest():
    for t in TICKERS:
        try:
            v = yf.Ticker(t).info.get("shortPercentOfFloat")
            SHORT_INTEREST[t] = round(v * 100, 1) if v else None
        except Exception:
            SHORT_INTEREST[t] = None


# ----------------------------------------------------------------------
# OPTIONS POLLER — 3 expiries per ticker: GEX ladder, DEX, IV, magnet
# ----------------------------------------------------------------------
def _expiry_label(exp: str) -> str:
    try:
        d = datetime.fromisoformat(exp[:10]).date()
        dte = (d - datetime.now().date()).days
        return f"{d.month}/{d.day} ({dte}d)"
    except ValueError:
        return exp[:10]


def _analyze_expiry(sid: int, exp: str, spot: float) -> dict | None:
    try:
        calls = QT.option_quotes(sid, exp, "Call")
        time.sleep(0.05)
        puts = QT.option_quotes(sid, exp, "Put")
        time.sleep(0.05)
    except Exception:
        return None

    cv = sum(q.get("volume") or 0 for q in calls)
    pv = sum(q.get("volume") or 0 for q in puts)
    ladder: dict[float, float] = {}
    gex = dex = 0.0
    atm_iv, atm_dist = None, 1e9
    cheap: list[dict] = []

    for q, sign in [(c, +1) for c in calls] + [(p, -1) for p in puts]:
        oi = q.get("openInterest") or 0
        g = q.get("gamma") or 0
        dlt = q.get("delta") or 0
        m = STRIKE_RE.search(q.get("symbol", ""))
        k = float(m.group(1)) if m else None
        ask = q.get("askPrice") or 0
        volq = q.get("volume") or 0
        if (k is not None and CHEAP_MIN_ASK <= ask <= CHEAP_MAX_ASK
                and volq >= CHEAP_MIN_VOL):
            cheap.append({"cp": "C" if sign > 0 else "P", "strike": k,
                          "ask": ask, "vol": volq, "oi": oi,
                          "delta": round(dlt, 3)})
        if oi and g:
            dg = sign * g * oi * 100 * spot * spot * 0.01
            gex += dg
            if k is not None:
                ladder[k] = ladder.get(k, 0.0) + dg
        if oi and dlt:
            dex += dlt * oi * 100 * spot
        iv = q.get("volatility") or 0
        if k is not None and iv and abs(k - spot) < atm_dist:
            atm_dist, atm_iv = abs(k - spot), iv

    magnet = (sum(k * abs(v) for k, v in ladder.items())
              / sum(abs(v) for v in ladder.values())) if ladder else None
    cp = cv / max(pv, 1)

    # crude bias: call/put tilt + price vs magnet. NOT DealerFlow's score.
    bias = 50 + 25 * max(min((cp - 1) / 0.8, 1), -1)
    if magnet:
        bias += 15 * (1 if spot >= magnet else -1)
    bias = int(max(5, min(95, bias)))

    return {
        "label": _expiry_label(exp),
        "ladder": ladder,
        "cheap": cheap,
        "netgex_m": round(gex / 1e6, 1),
        "dex_m": round(dex / 1e6, 1),
        "cp": round(cp, 2),
        "cv": cv, "pv": pv,
        "iv": round(atm_iv, 1) if atm_iv else None,
        "magnet": round(magnet, 2) if magnet else None,
        "bias": bias,
    }


def _poll_options_flow():
    for t, sid in QT.symbol_ids.items():
        try:
            EXPIRIES[t] = QT.expiries(sid, N_EXPIRIES)
        except Exception:
            pass
        time.sleep(0.15)

    while True:
        cycle_cheap: list[dict] = []
        for t, sid in list(QT.symbol_ids.items()):
            spot = price_hist[t][-1] if price_hist.get(t) else None
            exps = EXPIRIES.get(t) or []
            if not spot or not exps:
                continue
            packs = [p for p in (_analyze_expiry(sid, e, spot) for e in exps) if p]
            if not packs:
                continue

            front = packs[0]
            tot = front["cv"] + front["pv"]
            oi_proxy = sum(abs(v) for v in front["ladder"].values()) or 1
            call_share = front["cv"] / max(tot, 1)
            flow_score = round(100 * (
                0.6 * min(max((call_share - 0.5) / 0.3, 0), 1)
                + 0.4 * min(tot / max(oi_proxy / 1e4, 1) / 0.4, 1)
            )) if tot else 0
            wall = (max(front["ladder"], key=lambda k: abs(front["ladder"][k]))
                    if front["ladder"] else None)

            # IV crush risk: absolute level + where it sits vs THIS
            # ticker's own recent normal (100% IV is unremarkable on a
            # meme stock, alarming on a mega-cap) + an event-window flag
            # when IV jumps between expiries (the earnings-window tell)
            hist = IV_HISTORY.setdefault(t, [])
            iv_now = front.get("iv")
            if iv_now:
                hist.append(iv_now)
                del hist[:-IV_HIST_MAX]
            iv_pctl = (round(sum(x <= iv_now for x in hist) / len(hist) * 100)
                      if iv_now and len(hist) >= 5 else None)
            event_window = any(
                p2["iv"] and packs[0]["iv"] and p2["iv"] > packs[0]["iv"] * 1.25
                for p2 in packs[1:] if p2.get("iv")
            )
            if iv_now and iv_now >= 80:
                crush = "HIGH — expensive, event-priced" if event_window \
                    else "HIGH — expensive"
            elif iv_pctl is not None and iv_pctl >= 80:
                crush = "ELEVATED for this name"
            elif event_window:
                crush = "EVENT AHEAD (later expiry pricier)"
            else:
                crush = "normal"

            OPTIONS_FLOW[t] = {
                "packs": packs,
                "cp_ratio": front["cp"],
                "flow_score": min(flow_score, 100),
                "gex_m": front["netgex_m"],
                "wall": wall,
                "bias": front["bias"],
                "iv_now": iv_now,
                "iv_pctl": iv_pctl,
                "crush": crush,
            }
            # session baseline: first value seen per (expiry, strike)
            base = LADDER_BASELINE.setdefault(t, {})
            for p in packs:
                for k, v in p["ladder"].items():
                    base.setdefault((p["label"], k), v)
                for c in p.get("cheap", []):
                    cycle_cheap.append({
                        "ticker": t, "cp": c["cp"], "strike": c["strike"],
                        "exp": p["label"], "ask": c["ask"],
                        "cost_$": round(c["ask"] * 100),
                        "dist_%": round((c["strike"] / spot - 1) * 100, 1),
                        "delta": c["delta"], "vol": c["vol"], "oi": c["oi"],
                        "IV": p.get("iv"),
                        "crush_risk": "HIGH" if p.get("iv") and p["iv"] >= 80
                        else ("elev" if p.get("iv") and p["iv"] >= 60
                              else ""),
                    })

        # publish the board: most actively traded first (where the crowd
        # is actually betting), then cheapest
        CHEAP_STATE["rows"] = sorted(cycle_cheap,
                                     key=lambda r: (-r["vol"], r["ask"]))[:40]

        # ladder history to disk every LADDER_LOG_EVERY seconds
        now = time.time()
        if now - LADDER_LOG_STATE["last"] >= LADDER_LOG_EVERY:
            LADDER_LOG_STATE["last"] = now
            try:
                ts = datetime.now().isoformat(timespec="seconds")
                lines = []
                for t2, fl in list(OPTIONS_FLOW.items()):
                    for p in fl["packs"]:
                        for k, v in p["ladder"].items():
                            lines.append(f"{ts},{t2},{p['label']},{k},{round(v)}")
                if lines:
                    new = not LADDER_LOG_FILE.exists()
                    with LADDER_LOG_FILE.open("a") as f:
                        if new:
                            f.write("ts,ticker,expiry,strike,gex\n")
                        f.write("\n".join(lines) + "\n")
            except Exception:
                pass
        time.sleep(OPTIONS_POLL_SECONDS)


def _poll_movers():
    """Market-wide discovery: Yahoo's predefined screeners (gainers,
    losers, most active). Unofficial endpoint — fails soft to an empty
    board. Filters out sub-$1 and illiquid names."""
    while True:
        rows: dict[str, dict] = {}
        for scr, tag in (("day_gainers", "gainer"), ("day_losers", "loser"),
                         ("most_actives", "active")):
            try:
                res = yf.screen(scr, count=25)
                quotes = res.get("quotes", []) if isinstance(res, dict) else []
            except Exception:
                quotes = []
            for q in quotes:
                sym = q.get("symbol")
                price = q.get("regularMarketPrice") or 0
                avgv = q.get("averageDailyVolume3Month") or 0
                if not sym or price < 1 or price * avgv < 5e6:
                    continue  # skip penny/illiquid noise
                if sym in rows:
                    if tag not in rows[sym]["src"]:
                        rows[sym]["src"] += "+" + tag
                    continue
                vol = q.get("regularMarketVolume") or 0
                dh = q.get("regularMarketDayHigh") or 0
                pre = q.get("preMarketChangePercent")
                rows[sym] = {
                    "ticker": sym,
                    "price": round(price, 2),
                    "chg_%": round(q.get("regularMarketChangePercent") or 0, 2),
                    "pre_%": round(pre, 2) if pre is not None else None,
                    "dHOD_%": (round((dh - price) / dh * 100, 2)
                               if dh else None),
                    "rvol_day": round(vol / avgv, 2) if avgv else None,
                    "mcap_$B": round((q.get("marketCap") or 0) / 1e9, 1),
                    "src": tag,
                    "on_list": "✓" if sym in GROUP_OF else "",
                }
        if rows:
            MOVERS_STATE["rows"] = sorted(
                rows.values(), key=lambda r: -abs(r["chg_%"]))[:30]
        time.sleep(MOVERS_POLL_SECONDS)


threading.Thread(target=_fetch_short_interest, daemon=True).start()
threading.Thread(target=_poll_options_flow, daemon=True).start()
threading.Thread(target=_poll_movers, daemon=True).start()
threading.Thread(target=_poll_macro, daemon=True).start()


# ----------------------------------------------------------------------
# WATCHLIST MANAGEMENT — add/remove from the UI, persists to watchlist.json
# ----------------------------------------------------------------------
def _backfill_new_ticker(t: str):
    """Volume profile / expiries / SI for a runtime-added ticker."""
    try:
        raw = yf.download([t], period=f"{PROFILE_DAYS + 2}d", interval="1m",
                          group_by="ticker", auto_adjust=True, progress=False)
        df = raw[t].dropna()
        df = df[df.index.time >= dtime(9, 30)]
        today = df.index[-1].date()
        past = df[df.index.date != today]
        PROFILES[t] = (
            past.assign(minute=past.index.time)
                .groupby([past.index.date, "minute"])["Volume"].sum()
                .groupby(level=0).cumsum()
                .groupby(level=1).mean()
        )
        ADV_DOLLARS[t] = float((past["Close"] * past["Volume"])
                               .groupby(past.index.date).sum().mean())
        spot_ = float(past["Close"].iloc[-1])
        PREV_CLOSE[t] = spot_
        PROFILE_STEP[t] = max(0.01, round(spot_ * 0.0025, 2))
        lvls = (past["Close"] / PROFILE_STEP[t]).round() * PROFILE_STEP[t]
        PRICE_PROFILE[t] = past.groupby(lvls)["Volume"].sum().to_dict()
    except Exception:
        pass
    try:
        EXPIRIES[t] = QT.expiries(QT.symbol_ids[t], N_EXPIRIES)
    except Exception:
        pass
    try:
        v = yf.Ticker(t).info.get("shortPercentOfFloat")
        SHORT_INTEREST[t] = round(v * 100, 1) if v else None
    except Exception:
        pass


def add_ticker(t: str, group: str) -> str:
    t = (t or "").strip().upper()
    if not t:
        return "Type a ticker first."
    if t in GROUP_OF:
        return f"{t} is already on the watchlist."
    try:
        syms = QT._get("v1/symbols", names=t).get("symbols", [])
    except requests.RequestException as e:
        return f"Questrade error: {e}"
    if not syms:
        return f"Questrade couldn't find '{t}'."
    QT.symbol_ids[t] = syms[0]["symbolId"]
    group = (group or "Custom").strip() or "Custom"
    WATCHLIST.setdefault(group, []).append(t)
    GROUP_OF[t] = group
    price_hist[t] = deque(maxlen=int(300 / POLL_SECONDS))
    imbalance_ema[t] = 0.5
    hod[t] = 0.0
    SHORT_INTEREST[t] = None
    _save_watchlist()
    threading.Thread(target=_backfill_new_ticker, args=(t,),
                     daemon=True).start()
    return (f"Added {t} to '{group}'. Price is live now; RVOL/options "
            "fill in over the next 1-2 min.")


def remove_ticker(t: str) -> str:
    t = (t or "").strip().upper()
    if t not in GROUP_OF:
        return f"'{t}' isn't on the watchlist."
    g = GROUP_OF.pop(t)
    if t in WATCHLIST.get(g, []):
        WATCHLIST[g].remove(t)
        if not WATCHLIST[g]:
            del WATCHLIST[g]
    QT.symbol_ids.pop(t, None)
    for d in (price_hist, imbalance_ema, imbalance_hist, hod, PROFILES,
              ADV_DOLLARS, PRICE_PROFILE, PROFILE_STEP, prev_day_vol,
              OPTIONS_FLOW, EXPIRIES, SHORT_INTEREST):
        d.pop(t, None)
    _save_watchlist()
    return f"Removed {t}."


# ----------------------------------------------------------------------
# STOCK SCAN — pop, coil, book pressure, rel strength, halt
# ----------------------------------------------------------------------
def scan() -> pd.DataFrame:
    rows = []
    quotes = QT.quotes()

    qqq_chg = 0.0
    for q in quotes:
        if q.get("symbol") == "QQQ":
            p = q.get("lastTradePrice") or 0
            ref = PREV_CLOSE.get("QQQ") or q.get("openPrice") or 0
            if p and ref:
                qqq_chg = (p / ref - 1) * 100
            break

    for q in quotes:
        t = q.get("symbol")
        price = q.get("lastTradePrice") or 0
        if not t or not price:
            continue
        open_ = q.get("openPrice") or price
        day_high = max(q.get("highPrice") or price, price)
        hod[t] = max(hod.get(t, 0.0), day_high)
        vol = q.get("volume") or 0
        bid_sz, ask_sz = q.get("bidSize") or 0, q.get("askSize") or 0
        # chg% measured from PREVIOUS CLOSE (standard convention) so gap
        # moves aren't hidden; gap% = the overnight move alone
        pc = PREV_CLOSE.get(t)
        ref = pc or open_
        pct_chg = (price / ref - 1) * 100 if ref else 0.0
        gap_pct = round((open_ / pc - 1) * 100, 2) if pc and open_ else None

        imbalance_ema.setdefault(t, 0.5)
        if bid_sz + ask_sz > 0:
            raw = bid_sz / (bid_sz + ask_sz)
            imbalance_ema[t] = IMBALANCE_EMA * raw + (1 - IMBALANCE_EMA) * imbalance_ema[t]
        imb = imbalance_ema[t]
        imbalance_hist.setdefault(t, deque(maxlen=6)).append(imb)

        # volume delta since last poll (feeds profile + VWAP fallback)
        delta = (vol - prev_day_vol.get(t, vol)) if vol else 0
        if vol:
            prev_day_vol[t] = vol
        step = PROFILE_STEP.get(t)
        if step and delta > 0:
            lvl = round(price / step) * step
            pp = PRICE_PROFILE.setdefault(t, {})
            pp[lvl] = pp.get(lvl, 0) + delta

        # VWAP: prefer the exchange value from the quote if present;
        # otherwise accumulate from polls (measures from script start,
        # so launch pre-market for full-session accuracy)
        vwap = q.get("VWAP") or q.get("vwap") or 0
        if not vwap:
            if delta > 0:
                vwap_num[t] = vwap_num.get(t, 0.0) + delta * price
                vwap_den[t] = vwap_den.get(t, 0.0) + delta
            if vwap_den.get(t):
                vwap = vwap_num[t] / vwap_den[t]
        vs_vwap = round((price / vwap - 1) * 100, 2) if vwap else None

        prof = PROFILES.get(t)
        rvol = np.nan
        if prof is not None and len(prof) and vol:
            et_hour = (datetime.utcnow().hour - 4) % 24
            expected = prof[prof.index <= dtime(et_hour, datetime.utcnow().minute)]
            if len(expected) and expected.iloc[-1] > 0:
                rvol = vol / expected.iloc[-1]

        price_hist.setdefault(t, deque(maxlen=int(300 / POLL_SECONDS))).append(price)
        ph = price_hist[t]
        thrust = (price / ph[0] - 1) * 100 if len(ph) > 1 else 0.0
        dist_hod = (hod[t] - price) / hod[t] if hod[t] else 1.0

        if len(ph) > 6:
            rng = (max(ph) - min(ph)) / price * 100
            tight = max(1 - rng / COIL_RANGE_PCT, 0)
            press = min(max((imb - 0.55) / 0.25, 0), 1)
            vol_ok = min(max((rvol - 1.0), 0), 1) if not np.isnan(rvol) else 0
            near = max(1 - dist_hod / (HOD_TIGHT * 4), 0)
            quiet = 1 - min(abs(thrust) / 0.5, 1)
            coil = round(100 * (0.30 * tight + 0.30 * press + 0.20 * vol_ok
                                + 0.10 * near + 0.10 * quiet))
        else:
            coil = 0

        s_rvol = 30 * min(max(((rvol or 0) - 1) / 2, 0), 1) if not np.isnan(rvol) else 0
        s_imb = 20 * min(max((imb - 0.5) / 0.35, 0), 1)
        s_hod = min(20, 15 * max(1 - dist_hod / HOD_TIGHT, 0)) if dist_hod < HOD_TIGHT * 3 else 0
        s_thr = 15 * min(abs(thrust) / 0.8, 1) * (1 if thrust > 0 else 0.3)
        s_chg = 20 * min(abs(pct_chg) / 3.0, 1) * (1 if pct_chg > 0 else 0.3)
        score = round(s_rvol + s_imb + s_hod + s_thr + s_chg, 1)

        fl = OPTIONS_FLOW.get(t, {})
        rows.append({
            "group": GROUP_OF.get(t, "Other"),
            "ticker": t,
            "halt": "⛔" if q.get("isHalted") else "",
            "price": round(price, 2),
            "ADV_$M": (round(ADV_DOLLARS[t] / 1e6)
                       if t in ADV_DOLLARS else None),
            "pct_change": round(pct_chg, 2),
            "gap%": gap_pct,
            "rel_QQQ": round(pct_chg - qqq_chg, 2),
            "vs_vwap_%": vs_vwap,
            "rvol": round(rvol, 2) if not np.isnan(rvol) else None,
            "book_press": round(imb, 2),
            "book_drop": round(imbalance_hist[t][0] - imb, 3)
            if len(imbalance_hist[t]) >= 4 else 0.0,
            "dist_hod_%": round(dist_hod * 100, 2),
            "thrust_5m_%": round(thrust, 2),
            "coil": coil,
            "SI_%float": SHORT_INTEREST.get(t),
            "cp_ratio": fl.get("cp_ratio"),
            "flow": fl.get("flow_score"),
            "GEX_M": fl.get("gex_m"),
            "wall": fl.get("wall"),
            "bias": fl.get("bias"),
            "dollar_volume": vol * price if vol else price,
            "pop_score": score,
        })
    return pd.DataFrame(rows)


def log_scores(df: pd.DataFrame):
    """Append every refresh to CSV -> backtest your thresholds later."""
    try:
        out = df.drop(columns=["dollar_volume"]).copy()
        out.insert(0, "ts", datetime.now().isoformat(timespec="seconds"))
        out.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    except Exception:
        pass  # never let logging break the scanner


# ----------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------
DARK = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#14141f",
            font_color="#ddd")


def make_treemap(df: pd.DataFrame):
    df = df.copy()
    # sqrt-compress dollar volume: NVDA still reads bigger than RGTI,
    # but small/new tickers stay large enough to see and click
    df["tile_size"] = np.sqrt(df["dollar_volume"].clip(lower=1))
    df["label"] = (df["ticker"] + "<br>" + df["pct_change"].map("{:+.2f}%".format)
                   + "<br>⚡ " + df["pop_score"].map("{:.0f}".format))
    fig = px.treemap(df, path=["group", "ticker"], values="tile_size",
                     color="pop_score",
                     color_continuous_scale=["#1a1a2e", "#e67e22", "#e74c3c"],
                     range_color=[0, 100])
    fig.update_traces(text=df["label"], textinfo="text", textfont_size=12)
    fig.update_layout(margin=dict(t=32, l=5, r=5, b=5), height=560,
                      title=dict(text="tile size = $ volume · color = Pop "
                                      "Score (dark → orange → red)",
                                 font=dict(size=12)),
                      uirevision="keep", **DARK)
    return fig


def make_threepack(t: str):
    fig = go.Figure()
    fig.update_layout(height=560, margin=dict(t=45, l=10, r=10, b=10),
                      title=(f"{t} — dealer pack   (green = sticky wall / "
                             "stall · red = accelerant · 👑 = biggest)"),
                      # per-ticker revision: your zoom survives the 5s
                      # refresh, but switching tickers renders fresh
                      uirevision=f"tp-{t}", **DARK)
    data = OPTIONS_FLOW.get(t)
    spot = price_hist[t][-1] if price_hist.get(t) else None
    if not data or not spot:
        fig.update_layout(title=f"{t}: options data not loaded yet")
        return fig

    packs = data["packs"]
    all_strikes = sorted({k for p in packs for k in p["ladder"]
                          if abs(k - spot) / spot <= LADDER_BAND})
    if not all_strikes:
        all_strikes = sorted({k for p in packs for k in p["ladder"]})
    labels = [p["label"] for p in packs]
    base = LADDER_BASELINE.get(t, {})
    z, txt, cd = [], [], []
    y_idx = list(range(len(all_strikes)))
    for k in all_strikes:
        zr, tr = [], []
        for p in packs:
            cur = p["ladder"].get(k)
            if cur is None:
                zr.append(None)
                tr.append("—")
                continue
            zr.append(cur / 1e3)
            badge = ""
            b = base.get((p["label"], k))
            if b and abs(b) >= 1000:
                chg = (abs(cur) - abs(b)) / abs(b) * 100
                if abs(chg) >= 15:  # only badge meaningful moves
                    badge = f"  {max(min(chg, 999), -99):+.0f}%"
            tr.append(f"{cur / 1e3:+,.0f}K{badge}")
        z.append(zr)
        txt.append(tr)
        cd.append([k] * len(labels))

    # Rows are positioned by INTEGER INDEX (0..N-1) with explicit tick
    # labels — verified rendering. Strike strings previously got coerced
    # to a numeric axis and squashed all rows to the bottom.
    fig.add_trace(go.Heatmap(
        z=z, x=labels, y=y_idx,
        text=txt, texttemplate="%{text}", textfont=dict(size=11),
        zmid=0,
        colorscale=[[0, "#8b1a1a"], [0.5, "#0e0e1c"], [1, "#1e8449"]],
        showscale=True,
        colorbar=dict(title=dict(text="$K per 1%", font=dict(size=10)),
                      thickness=10, tickfont=dict(size=9)),
        customdata=cd,
        hovertemplate="%{customdata} @ %{x}: %{text}<extra></extra>",
        xgap=2, ygap=1,
    ))
    fig.update_yaxes(tickmode="array", tickvals=y_idx,
                     ticktext=[f"{k:g}" for k in all_strikes])

    # crowns: biggest absolute cell per expiry column
    for j in range(len(labels)):
        col = [(i, z[i][j]) for i in range(len(all_strikes)) if z[i][j] is not None]
        if col:
            i, _ = max(col, key=lambda p: abs(p[1]))
            fig.add_annotation(x=labels[j], y=i, text="👑",
                               showarrow=False, xshift=-46, font_size=13)
    # price marker on nearest strike row
    nearest_i = min(range(len(all_strikes)),
                    key=lambda i: abs(all_strikes[i] - spot))
    fig.add_annotation(x=labels[0], y=nearest_i, text=f"◀ {spot:.2f}",
                       showarrow=False, xshift=-110,
                       font=dict(color="#f1c40f", size=12))
    fig.update_layout(height=max(340, min(680, 90 + 24 * len(all_strikes))))
    return fig


def stats_block(t: str):
    data = OPTIONS_FLOW.get(t)
    if not data:
        return ""
    packs = data["packs"]
    C = {"pos": "#7bed9f", "neg": "#ff6b6b", "warn": "#f1c40f", "dim": "#aaa"}

    def td(v, color="#ddd"):
        return html.Td(v, style={"padding": "6px 12px", "color": color,
                                 "textAlign": "right",
                                 "borderBottom": "1px solid #1e1e30"})

    def row(name, cells):
        return html.Tr([html.Td(name, style={
            "padding": "6px 12px", "color": "#8ecdf7",
            "borderBottom": "1px solid #1e1e30"})] + cells)

    rows = [
        html.Tr([html.Th("", style={"background": "#1a1a2e"})] +
                [html.Th(p["label"], style={
                    "padding": "6px 12px", "color": "#eee",
                    "background": "#1a1a2e", "textAlign": "right"})
                 for p in packs]),
        row("Bias", [td(f'{p["bias"]} {"UP" if p["bias"] >= 58 else "DOWN" if p["bias"] <= 42 else "FLAT"}',
                        C["pos"] if p["bias"] >= 58 else C["neg"] if p["bias"] <= 42 else C["dim"])
                     for p in packs]),
        row("NetGEX $M", [td(f'{p["netgex_m"]:+.1f}',
                             C["pos"] if p["netgex_m"] > 0 else C["neg"]) for p in packs]),
        row("DEX $M", [td(f'{p["dex_m"]:+.1f}') for p in packs]),
        row("C/P vol", [td(f'{p["cp"]:.2f}',
                           C["pos"] if p["cp"] > 1.2 else C["neg"] if p["cp"] < 0.8 else "#ddd")
                        for p in packs]),
        row("IV ATM", [td(f'{p["iv"]}%' if p["iv"] else "—",
                          C["warn"] if p["iv"] and p["iv"] > 80 else "#ddd") for p in packs]),
        row("Magnet", [td(f'{p["magnet"]}' if p["magnet"] else "—") for p in packs]),
    ]
    crush = data.get("crush")
    if crush and crush != "normal":
        cc = C["warn"] if "HIGH" in crush else "#e67e22"
        rows.append(html.Tr([
            html.Td("⚠ IV crush risk", style={
                "padding": "6px 12px", "color": "#8ecdf7",
                "borderBottom": "1px solid #1e1e30"}),
            html.Td(crush, colSpan=len(packs), style={
                "padding": "6px 12px", "color": cc, "fontWeight": "bold",
                "borderBottom": "1px solid #1e1e30"}),
        ]))
    # wall strength: king cell vs the ticker's avg daily dollar volume.
    # This is what makes cell sizes comparable ACROSS tickers:
    # $29M on AAPL and $500K on RKLB can both be "STRONG".
    adv = ADV_DOLLARS.get(t)
    if adv:
        def strength(p):
            if not p["ladder"]:
                return td("—")
            king = max(abs(v) for v in p["ladder"].values())
            pct = king / adv * 100
            if pct >= 0.2:
                return td(f"{pct:.2f}% STRONG", C["warn"])
            if pct >= 0.05:
                return td(f"{pct:.2f}% modest")
            return td(f"{pct:.2f}% noise", C["dim"])
        rows.append(row("Wall/ADV", [strength(p) for p in packs]))
    return html.Table(rows, style={"borderCollapse": "collapse",
                                   "background": "#101020",
                                   "borderRadius": "6px", "width": "100%",
                                   "fontSize": "13px"})


def make_vprofile(t: str):
    """Volume-at-price profile: where trading memory lives.
    Gold=Terminal (heavy node, reversals) · Green=Friction (S/R) ·
    Blue=Transit · Purple=Void (air pocket, fast moves)."""
    fig = go.Figure()
    fig.update_layout(height=320, margin=dict(t=45, l=10, r=60, b=30),
                      title=f"{t} — volume profile",
                      uirevision=f"vp-{t}", **DARK)
    prof = PRICE_PROFILE.get(t)
    spot = price_hist[t][-1] if price_hist.get(t) else None
    step = PROFILE_STEP.get(t)
    if not prof or not spot or not step:
        fig.update_layout(title=f"{t}: volume profile not built yet")
        return fig

    # aggregate to display bins (~0.75% of price), then render the FULL
    # ±band range: levels with no trading history show as 'Uncharted' —
    # a stock at its highs has empty structure overhead, and that
    # absence (behaves like Void) is information
    dstep = step * 3
    agg: dict[int, float] = {}
    for k, v in prof.items():
        if abs(k - spot) / spot <= LADDER_BAND:
            n = round(k / dstep)
            agg[n] = agg.get(n, 0) + v
    if not agg:
        fig.update_layout(title=f"{t}: no volume near current price")
        return fig
    lo = round(spot * (1 - LADDER_BAND) / dstep)
    hi = round(spot * (1 + LADDER_BAND) / dstep)
    # trim gray padding: at most UNCHARTED_PAD rows beyond charted data,
    # but always keep a few rows around the current price
    charted = sorted(agg)
    lo = max(lo, charted[0] - UNCHARTED_PAD)
    hi = min(hi, charted[-1] + UNCHARTED_PAD)
    spot_bin = round(spot / dstep)
    lo = min(lo, spot_bin - 2)
    hi = max(hi, spot_bin + 2)
    levels = [n * dstep for n in range(lo, hi + 1)]
    vols = [agg.get(n, 0.0) for n in range(lo, hi + 1)]
    nzranks = iter(pd.Series([v for v in vols if v > 0]).rank(pct=True))

    def zone(r):
        if r >= 0.85:
            return "Terminal (reversal)", "#f1c40f"
        if r >= 0.65:
            return "Friction (S/R)", "#1e8449"
        if r >= 0.45:
            return "Transit", "#2e86c1"
        return "Void (air pocket)", "#3d2a5c"

    names, colors = [], []
    for v in vols:
        if v <= 0:
            names.append("Uncharted (no history)")
            colors.append("#26263a")
        else:
            n, c = zone(next(nzranks))
            names.append(n)
            colors.append(c)
    vmax = max(vols) or 1
    xdisp = [v if v > 0 else vmax * 0.015 for v in vols]  # keep visible
    y_idx = list(range(len(levels)))
    fig.add_trace(go.Bar(
        x=xdisp, y=y_idx, orientation="h", marker_color=colors,
        customdata=[[levels[i], names[i], vols[i]] for i in y_idx],
        hovertemplate="%{customdata[0]:.2f}: %{customdata[2]:,.0f} sh — "
                      "%{customdata[1]}<extra></extra>",
    ))
    fig.update_yaxes(tickmode="array", tickvals=y_idx,
                     ticktext=[f"{k:.2f}" for k in levels])
    nearest_i = min(y_idx, key=lambda i: abs(levels[i] - spot))
    fig.add_annotation(x=max(vols), y=nearest_i, text=f"◀ {spot:.2f}",
                       showarrow=False, xanchor="left",
                       font=dict(color="#f1c40f", size=12))
    fig.update_layout(
        height=max(320, min(700, 80 + 16 * len(levels))),
        title=(f"{t} — volume profile   (gold=Terminal/reversal · "
               "green=Friction · blue=Transit · purple=Void/air pocket)"),
        xaxis_title="shares traded at level (5 days + today live)")
    fig.update_xaxes(gridcolor="#222")
    return fig


def make_gexchange(t: str):
    """GEX Δ since session start: blue = wall building, purple = melting.
    Change is in MAGNITUDE (|now| vs |baseline|), so a negative cell
    getting more negative also reads as 'building'."""
    fig = go.Figure()
    fig.update_layout(height=420, margin=dict(t=45, l=10, r=10, b=10),
                      title=f"{t} — GEX change", uirevision=f"gc-{t}", **DARK)
    data = OPTIONS_FLOW.get(t)
    base = LADDER_BASELINE.get(t)
    spot = price_hist[t][-1] if price_hist.get(t) else None
    if not data or not base or not spot:
        fig.update_layout(title=f"{t}: GEX Δ builds after the first "
                                "options cycle")
        return fig
    packs = data["packs"]
    labels = [p["label"] for p in packs]
    all_strikes = sorted({k for p in packs for k in p["ladder"]
                          if abs(k - spot) / spot <= LADDER_BAND})
    if not all_strikes:
        return fig
    y_idx = list(range(len(all_strikes)))
    z, txt, cd = [], [], []
    for k in all_strikes:
        rz, rt = [], []
        for p in packs:
            cur = p["ladder"].get(k)
            b = base.get((p["label"], k))
            if cur is None:
                rz.append(None)
                rt.append("—")
            elif b is None or abs(b) < 1000:
                rz.append(None)
                rt.append(f"{cur / 1e3:+,.0f}K")
            else:
                chg = (abs(cur) - abs(b)) / abs(b) * 100
                chg = max(min(chg, 300), -300)
                rz.append(chg)
                rt.append(f"{cur / 1e3:+,.0f}K  {chg:+.0f}%")
        z.append(rz)
        txt.append(rt)
        cd.append([k] * len(labels))
    fig.add_trace(go.Heatmap(
        z=z, x=labels, y=y_idx, text=txt, texttemplate="%{text}",
        textfont=dict(size=10), zmid=0, zmin=-100, zmax=100,
        colorscale=[[0, "#8e44ad"], [0.5, "#0e0e1c"], [1, "#2e86c1"]],
        showscale=True,
        colorbar=dict(title=dict(text="Δ% vs open", font=dict(size=10)),
                      thickness=10, tickfont=dict(size=9)),
        customdata=cd,
        hovertemplate="%{customdata} @ %{x}: %{text} vs session "
                      "open<extra></extra>",
        xgap=2, ygap=1))
    fig.update_yaxes(tickmode="array", tickvals=y_idx,
                     ticktext=[f"{k:g}" for k in all_strikes])
    nearest_i = min(y_idx, key=lambda i: abs(all_strikes[i] - spot))
    fig.add_annotation(x=labels[0], y=nearest_i, text=f"◀ {spot:.2f}",
                       showarrow=False, xshift=-110,
                       font=dict(color="#f1c40f", size=12))
    fig.update_layout(
        height=max(340, min(680, 90 + 24 * len(all_strikes))),
        title=(f"{t} — GEX Δ since session start "
               "(blue = wall building · purple = melting)"))
    return fig


def make_indexpacks():
    """SPY | QQQ | IWM front-expiry ladders side by side (own strike axes)."""
    avail = [t for t in INDEX_PACK
             if OPTIONS_FLOW.get(t) and price_hist.get(t)]
    fig = make_subplots(rows=1, cols=max(len(avail), 1),
                        horizontal_spacing=0.09,
                        subplot_titles=[
                            f"{t}  {price_hist[t][-1]:.2f}" for t in avail
                        ] or ["waiting for options data"])
    fig.update_layout(height=640, margin=dict(t=55, l=10, r=10, b=10),
                      title=("Index packs — front expiry   (green = sticky "
                             "· red = accelerant · 👑 = biggest)"), **DARK)
    for j, t in enumerate(avail, start=1):
        spot = price_hist[t][-1]
        front = OPTIONS_FLOW[t]["packs"][0]
        lad = front["ladder"]
        strikes = sorted(k for k in lad
                         if abs(k - spot) / spot <= INDEX_PACK_BAND)
        if not strikes:
            continue
        y_idx = list(range(len(strikes)))
        z = [[lad[k] / 1e3] for k in strikes]
        txt = [[f"{lad[k] / 1e3:+,.0f}K"] for k in strikes]
        fig.add_trace(go.Heatmap(
            z=z, x=[front["label"]], y=y_idx, text=txt,
            texttemplate="%{text}", textfont=dict(size=10),
            zmid=0, showscale=False,
            colorscale=[[0, "#8b1a1a"], [0.5, "#0e0e1c"], [1, "#1e8449"]],
            customdata=[[k] for k in strikes],
            hovertemplate="%{customdata}: %{text}<extra>" + t + "</extra>",
            xgap=2, ygap=1), row=1, col=j)
        fig.update_yaxes(tickmode="array", tickvals=y_idx,
                         ticktext=[f"{k:g}" for k in strikes], row=1, col=j)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        ki = max(y_idx, key=lambda i: abs(z[i][0]))
        fig.add_annotation(x=front["label"], y=ki, text="👑",
                           showarrow=False, xshift=-52, font_size=12,
                           row=1, col=j)
        ni = min(y_idx, key=lambda i: abs(strikes[i] - spot))
        fig.add_annotation(x=front["label"], y=ni, text=f"◀ {spot:.2f}",
                           showarrow=False, xshift=78,
                           font=dict(color="#f1c40f", size=11),
                           row=1, col=j)
    fig.update_layout(uirevision="idxpack")
    return fig


CANDLE_CACHE = {"key": None, "ts": 0.0, "df": None}
CANDLE_HOURS = {"OneMinute": 10, "FiveMinutes": 30, "FifteenMinutes": 96,
                "OneHour": 400, "FourHours": 24 * 120, "OneDay": 4400}
CANDLE_LABEL = {"OneMinute": "1m", "FiveMinutes": "5m",
                "FifteenMinutes": "15m", "OneHour": "1h", "FourHours": "4h",
                "OneDay": "1D"}


def _detect_fvgs(df: pd.DataFrame, max_zones: int = 12):
    """Fair value gaps: 3-candle geometry, no judgment calls.
    Bullish FVG: candle[i-2].high < candle[i].low (untraded gap below).
    Bearish FVG: candle[i-2].low > candle[i].high (untraded gap above).
    A gap is 'filled' once price later trades back into its range."""
    zones = []
    h, l = df["high"].values, df["low"].values
    n = len(df)
    for i in range(2, n):
        if h[i - 2] < l[i]:              # bullish gap
            top, bot, bull = l[i], h[i - 2], True
        elif l[i - 2] > h[i]:             # bearish gap
            top, bot, bull = l[i - 2], h[i], False
        else:
            continue
        filled_at = None
        for j in range(i + 1, n):
            if l[j] <= top and h[j] >= bot:  # price re-entered the gap
                filled_at = j
                break
        zones.append({
            "x0": df["start"].iloc[i - 2], "x1": df["start"].iloc[
                filled_at if filled_at is not None else n - 1],
            "top": top, "bot": bot, "bull": bull,
            "filled": filled_at is not None,
        })
    return zones[-max_zones:]


def _detect_fractals(df: pd.DataFrame, max_marks: int = 40):
    """Bill Williams fractals: 5-candle swing points, pure geometry.
    Swing HIGH at i: high[i] is the max of high[i-2..i+2].
    Swing LOW  at i: low[i]  is the min of low[i-2..i+2].
    Needs 2 candles AFTER the pivot to confirm — the most recent 2 bars
    can never be confirmed yet, that's normal, not a bug."""
    h, l = df["high"].values, df["low"].values
    n = len(df)
    highs, lows = [], []
    for i in range(2, n - 2):
        window_h = h[i - 2:i + 3]
        window_l = l[i - 2:i + 3]
        if h[i] == window_h.max() and (window_h == window_h.max()).sum() == 1:
            highs.append(i)
        if l[i] == window_l.min() and (window_l == window_l.min()).sum() == 1:
            lows.append(i)
    return highs[-max_marks:], lows[-max_marks:]


def make_candles(t: str, interval: str = "FiveMinutes"):
    """Native candles from Questrade (real-time) with VWAP + EMA21/SMA50/EMA200."""
    interval = interval if interval in CANDLE_HOURS else "FiveMinutes"
    fig = go.Figure()
    fig.update_layout(height=520, margin=dict(t=45, l=10, r=10, b=20),
                      title=(f"{t} — {CANDLE_LABEL[interval]} candles "
                             "(Questrade, real-time)  ·  green/red zones = "
                             "fair value gaps (dim = filled)"),
                      uirevision=f"cd-{t}-{interval}",
                      xaxis_rangeslider_visible=False, **DARK)
    sid = QT.symbol_ids.get(t)
    if not sid:
        return fig
    now = time.time()
    key = (t, interval)
    if (CANDLE_CACHE["key"] != key or CANDLE_CACHE["df"] is None
            or now - CANDLE_CACHE["ts"] > 15):
        try:
            cs = QT.candles(sid, hours=CANDLE_HOURS[interval],
                            interval=interval)
            df = pd.DataFrame(cs)
            if df.empty:
                fig.update_layout(title=f"{t}: no candle data")
                return fig
            df["start"] = pd.to_datetime(df["start"])
            CANDLE_CACHE.update(key=key, ts=now, df=df)
        except Exception:
            if CANDLE_CACHE["key"] != key or CANDLE_CACHE["df"] is None:
                fig.update_layout(title=f"{t}: candle fetch failed")
                return fig
    df = CANDLE_CACHE["df"]
    # session VWAP anchored to the most recent trading day in the data
    last_day = df["start"].dt.date.iloc[-1]
    day = df[df["start"].dt.date == last_day]
    typ = (day["high"] + day["low"] + day["close"]) / 3
    cum_v = day["volume"].cumsum().replace(0, np.nan)
    day_vwap = (typ * day["volume"]).cumsum() / cum_v
    fig.add_trace(go.Candlestick(
        x=df["start"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"], name=t,
        increasing_line_color="#1e8449", decreasing_line_color="#c0392b"))
    fig.add_trace(go.Scatter(x=df["start"], y=df["close"].ewm(span=21).mean(),
                             name="EMA 21",
                             line=dict(color="#e67e22", width=1)))
    fig.add_trace(go.Scatter(x=df["start"], y=df["close"].rolling(50).mean(),
                             name="SMA 50",
                             line=dict(color="#2e86c1", width=1.2)))
    fig.add_trace(go.Scatter(x=df["start"], y=df["close"].ewm(span=200).mean(),
                             name="EMA 200",
                             line=dict(color="#c9a7f5", width=1.4)))
    if interval != "OneDay":  # session VWAP is an intraday concept
        fig.add_trace(go.Scatter(x=day["start"], y=day_vwap, name="VWAP",
                                 line=dict(color="#f1c40f", width=1.5)))

    # fair value gaps: shaded, dim once filled, solid while open
    for z in _detect_fvgs(df):
        color = "#1e8449" if z["bull"] else "#c0392b"
        fig.add_shape(type="rect", x0=z["x0"], x1=z["x1"],
                     y0=z["bot"], y1=z["top"],
                     fillcolor=color, opacity=0.12 if z["filled"] else 0.28,
                     line=dict(width=0), layer="below")

    # fractals: confirmed swing highs/lows, pure 5-candle geometry
    high_i, low_i = _detect_fractals(df)
    if high_i:
        fig.add_trace(go.Scatter(
            x=df["start"].iloc[high_i], y=df["high"].iloc[high_i] * 1.001,
            mode="markers", name="Swing high",
            marker=dict(symbol="triangle-down", size=7, color="#e74c3c")))
    if low_i:
        fig.add_trace(go.Scatter(
            x=df["start"].iloc[low_i], y=df["low"].iloc[low_i] * 0.999,
            mode="markers", name="Swing low",
            marker=dict(symbol="triangle-up", size=7, color="#2ecc71")))

    fig.update_layout(legend=dict(orientation="h", y=1.06,
                                  font=dict(size=10)))
    fig.update_xaxes(gridcolor="#222")
    fig.update_yaxes(gridcolor="#222")
    return fig


# ----------------------------------------------------------------------
# APP LAYOUT — columns, not squares
# ----------------------------------------------------------------------
app = Dash(__name__)
app.title = "DealerFlow Scanner v2"

TABLE_STYLES = dict(
    sort_action="native",
    style_table={"overflowX": "auto", "height": "78vh", "overflowY": "auto"},
    style_header={"background": "#1a1a2e", "color": "#eee",
                  "fontWeight": "bold", "position": "sticky", "top": 0},
    style_cell={"background": "#14141f", "color": "#ddd",
                "padding": "5px", "textAlign": "center", "fontSize": "13px"},
    style_data_conditional=[
        {"if": {"filter_query": "{pop_score} >= 70"},
         "background": "#5c1a1a", "color": "#ffd7d7"},
        {"if": {"filter_query": "{pop_score} >= 45 && {pop_score} < 70"},
         "background": "#4a3410"},
        {"if": {"filter_query": "{book_press} >= 0.7", "column_id": "book_press"},
         "color": "#7bed9f", "fontWeight": "bold"},
        {"if": {"filter_query": "{book_press} <= 0.3", "column_id": "book_press"},
         "color": "#ff6b6b", "fontWeight": "bold"},
        {"if": {"filter_query": "{book_drop} >= 0.12", "column_id": "book_drop"},
         "background": "#1a2a3d", "color": "#7fd3f5", "fontWeight": "bold"},
        {"if": {"filter_query": "{coil} >= 65", "column_id": "coil"},
         "background": "#1e3a5f", "color": "#8ecdf7", "fontWeight": "bold"},
        {"if": {"filter_query": "{flow} >= 65", "column_id": "flow"},
         "background": "#3d2a5c", "color": "#c9a7f5", "fontWeight": "bold"},
        {"if": {"filter_query": "{GEX_M} < 0", "column_id": "GEX_M"},
         "color": "#ff6b6b", "fontWeight": "bold"},
        {"if": {"filter_query": "{GEX_M} > 0", "column_id": "GEX_M"},
         "color": "#7bed9f"},
        {"if": {"filter_query": "{rel_QQQ} >= 0.5", "column_id": "rel_QQQ"},
         "color": "#7bed9f"},
        {"if": {"filter_query": "{rel_QQQ} <= -0.5", "column_id": "rel_QQQ"},
         "color": "#ff6b6b"},
        {"if": {"filter_query": "{vs_vwap_%} > 0.1", "column_id": "vs_vwap_%"},
         "color": "#7bed9f"},
        {"if": {"filter_query": "{vs_vwap_%} < -0.1", "column_id": "vs_vwap_%"},
         "color": "#ff6b6b"},
        {"if": {"filter_query": "{bias} >= 58", "column_id": "bias"},
         "color": "#7bed9f"},
        {"if": {"filter_query": "{bias} <= 42", "column_id": "bias"},
         "color": "#ff6b6b"},
        {"if": {"filter_query": "{halt} contains ⛔"},
         "background": "#6b1010", "color": "#ffffff"},
    ],
)

app.layout = html.Div(
    style={"fontFamily": "Inter, Arial", "background": "#0b0b13",
           "color": "#eee", "padding": "10px", "minHeight": "100vh"},
    children=[
        html.Div(id="header", style={"fontSize": "17px", "fontWeight": "bold",
                                     "margin": "2px 0 6px"}),
        html.Div(id="signals", style={"padding": "7px 12px", "marginBottom": "8px",
                                      "background": "#1a1a2e",
                                      "borderRadius": "6px", "fontSize": "14px"}),
        html.Div(style={"display": "flex", "gap": "8px", "alignItems": "center",
                        "marginBottom": "8px", "flexWrap": "wrap"}, children=[
            dcc.Input(id="wl-ticker", placeholder="TICKER", debounce=True,
                      style={"background": "#14141f", "color": "#eee",
                             "border": "1px solid #333", "padding": "6px",
                             "width": "110px"}),
            dcc.Input(id="wl-group", placeholder="Group (optional)",
                      style={"background": "#14141f", "color": "#eee",
                             "border": "1px solid #333", "padding": "6px",
                             "width": "160px"}),
            html.Button("Add", id="wl-add", n_clicks=0,
                        style={"background": "#1e8449", "color": "#fff",
                               "border": "none", "padding": "7px 16px",
                               "borderRadius": "4px", "cursor": "pointer"}),
            html.Button("Remove", id="wl-rm", n_clicks=0,
                        style={"background": "#8b1a1a", "color": "#fff",
                               "border": "none", "padding": "7px 16px",
                               "borderRadius": "4px", "cursor": "pointer"}),
            html.Span(id="wl-status",
                      style={"color": "#8ecdf7", "fontSize": "13px"}),
        ]),
        html.Div(style={"display": "flex", "gap": "12px", "flexWrap": "wrap"},
                 children=[
            # LEFT COLUMN — the scanner table
            html.Div(style={"flex": "1.35", "minWidth": "620px"}, children=[
                html.Div("Scanner — click a row for its dealer pack",
                         style={"color": "#8ecdf7", "marginBottom": "4px"}),
                dash_table.DataTable(id="scanner", **TABLE_STYLES),
            ]),
            # RIGHT COLUMN — 3-pack / heatmap tabs
            html.Div(style={"flex": "1", "minWidth": "440px"}, children=[
                dcc.Tabs(
                    colors={"background": "#0b0b13", "border": "#1a1a2e",
                            "primary": "#e67e22"},
                    children=[
                        dcc.Tab(label="Dealer Pack",
                                style={"background": "#14141f", "color": "#aaa"},
                                selected_style={"background": "#1a1a2e",
                                                "color": "#eee"},
                                children=[dcc.Graph(id="threepack"),
                                          html.Div(id="statsblock",
                                                   style={"marginTop": "6px"})]),
                        dcc.Tab(label="Chart (TV)",
                                style={"background": "#14141f", "color": "#aaa"},
                                selected_style={"background": "#1a1a2e",
                                                "color": "#eee"},
                                children=[html.Iframe(
                                    id="tvchart",
                                    style={"width": "100%", "height": "640px",
                                           "border": "none",
                                           "marginTop": "6px"})]),
                        dcc.Tab(label="Index Packs",
                                style={"background": "#14141f", "color": "#aaa"},
                                selected_style={"background": "#1a1a2e",
                                                "color": "#eee"},
                                children=[dcc.Graph(id="indexpacks")]),
                        dcc.Tab(label="Heatmap",
                                style={"background": "#14141f", "color": "#aaa"},
                                selected_style={"background": "#1a1a2e",
                                                "color": "#eee"},
                                children=[dcc.Graph(id="heatmap")]),
                    ]),
            ]),
        ]),
        html.Div(dcc.Graph(id="vprofile"), style={"marginTop": "10px"}),
        html.Div(style={"marginTop": "10px"}, children=[
            dcc.RadioItems(
                id="cd-int",
                options=[{"label": "1m", "value": "OneMinute"},
                         {"label": "5m", "value": "FiveMinutes"},
                         {"label": "15m", "value": "FifteenMinutes"},
                         {"label": "1h", "value": "OneHour"},
                         {"label": "4h", "value": "FourHours"},
                         {"label": "1D", "value": "OneDay"}],
                value="FiveMinutes", inline=True,
                style={"color": "#ddd", "fontSize": "13px",
                       "marginBottom": "4px"},
                inputStyle={"marginLeft": "14px", "marginRight": "4px"}),
            dcc.Graph(id="candles"),
        ]),
        html.Div(dcc.Graph(id="gexchange"), style={"marginTop": "10px"}),
        html.Div(style={"marginTop": "10px"}, children=[
            html.Div("Market movers — top gainers / losers / most active "
                     "across the WHOLE market (~60s refresh). ✓ = already "
                     "on your watchlist. See one you like? Type it into "
                     "Add above to start tracking it with full signals. "
                     "Note: rvol_day is vs the 3-month FULL-day average, "
                     "so it reads low in the morning.",
                     style={"color": "#8ecdf7", "marginBottom": "4px",
                            "fontSize": "13px"}),
            dash_table.DataTable(
                id="movers", sort_action="native",
                style_table={"overflowX": "auto"},
                style_header={"background": "#1a1a2e", "color": "#eee",
                              "fontWeight": "bold"},
                style_cell={"background": "#14141f", "color": "#ddd",
                            "padding": "5px", "textAlign": "center",
                            "fontSize": "13px"},
                style_data_conditional=[
                    {"if": {"filter_query": "{chg_%} > 0",
                            "column_id": "chg_%"}, "color": "#7bed9f"},
                    {"if": {"filter_query": "{chg_%} < 0",
                            "column_id": "chg_%"}, "color": "#ff6b6b"},
                    {"if": {"filter_query": "{on_list} = ✓"},
                     "background": "#1a2438"},
                ]),
        ]),
        html.Div(style={"marginTop": "10px"}, children=[
            html.Div("Active cheap options — ask $"
                     f"{CHEAP_MIN_ASK:.2f}–${CHEAP_MAX_ASK:.2f}, ≥"
                     f"{CHEAP_MIN_VOL} contracts traded today, sorted by "
                     "volume: where the crowd is actually betting small "
                     "money. delta ≈ implied odds of paying. IV/crush_risk "
                     "= that contract's expiry is pricing a big move — "
                     "gold HIGH rows are the most vulnerable to IV crush "
                     "even if direction is right.",
                     style={"color": "#8ecdf7", "marginBottom": "4px",
                            "fontSize": "13px"}),
            dash_table.DataTable(
                id="cheap", sort_action="native",
                style_table={"overflowX": "auto"},
                style_header={"background": "#1a1a2e", "color": "#eee",
                              "fontWeight": "bold"},
                style_cell={"background": "#14141f", "color": "#ddd",
                            "padding": "5px", "textAlign": "center",
                            "fontSize": "13px"},
                style_data_conditional=[
                    {"if": {"filter_query": "{cp} = C", "column_id": "cp"},
                     "color": "#7bed9f"},
                    {"if": {"filter_query": "{cp} = P", "column_id": "cp"},
                     "color": "#ff6b6b"},
                    {"if": {"filter_query": "{crush_risk} = HIGH"},
                     "background": "#3d2a0a", "color": "#f1c40f"},
                    {"if": {"filter_query": "{crush_risk} = elev",
                            "column_id": "crush_risk"},
                     "color": "#e67e22"},
                ]),
        ]),
        dcc.Store(id="sel"),
        dcc.Interval(id="tick", interval=POLL_SECONDS * 1000, n_intervals=0),
    ],
)


# ----------------------------------------------------------------------
# CALLBACKS
# ----------------------------------------------------------------------
@app.callback(
    [Output("heatmap", "figure"), Output("scanner", "data"),
     Output("scanner", "columns"), Output("header", "children"),
     Output("signals", "children"), Output("indexpacks", "figure"),
     Output("cheap", "data"), Output("cheap", "columns"),
     Output("movers", "data"), Output("movers", "columns")],
    Input("tick", "n_intervals"),
)
def refresh(_):
    cheap_rows = CHEAP_STATE["rows"]
    cheap_cols = [{"name": c, "id": c} for c in
                  ["ticker", "cp", "strike", "exp", "ask", "cost_$",
                   "dist_%", "delta", "vol", "oi", "IV", "crush_risk"]]
    mover_rows = MOVERS_STATE["rows"]
    mover_cols = [{"name": c, "id": c} for c in
                  ["ticker", "price", "chg_%", "pre_%", "dHOD_%",
                   "rvol_day", "mcap_$B", "src", "on_list"]]
    try:
        df = scan()
    except requests.HTTPError as e:
        return (go.Figure(), [], [], f"Questrade API error: {e}", "",
                go.Figure(), cheap_rows, cheap_cols, mover_rows, mover_cols)
    if df.empty:
        return (go.Figure(), [], [], "No quotes (market closed?)", "",
                go.Figure(), cheap_rows, cheap_cols, mover_rows, mover_cols)

    log_scores(df)

    # columns ordered by decision importance: composites left,
    # slow reference data right (scrolling for SI/ADV is acceptable)
    table = df.sort_values("pop_score", ascending=False)[
        ["ticker", "price", "pop_score", "coil", "pct_change", "gap%",
         "rvol", "book_press", "book_drop", "rel_QQQ", "vs_vwap_%", "bias",
         "thrust_5m_%", "dist_hod_%", "cp_ratio", "flow", "GEX_M", "wall",
         "SI_%float", "ADV_$M", "halt"]
    ]
    SHORT = {"halt": "⛔", "pop_score": "pop", "pct_change": "chg%",
             "book_press": "book", "book_drop": "Δbook", "rel_QQQ": "rQQQ",
             "vs_vwap_%": "vwap%",
             "thrust_5m_%": "thr5m", "dist_hod_%": "dHOD%",
             "cp_ratio": "C/P", "GEX_M": "GEX$M",
             "SI_%float": "SI%", "ADV_$M": "ADV$M"}
    cols = [{"name": SHORT.get(c, c), "id": c} for c in table.columns]
    stamp = datetime.now().strftime("%H:%M:%S")

    halted = [r.ticker for r in df.itertuples() if r.halt]
    coils = [f"{r.ticker} {int(r.coil)}"
             for r in df.sort_values("coil", ascending=False).head(3).itertuples()
             if r.coil >= 40]
    pops = [f"{r.ticker} {int(r.pop_score)}"
            for r in df.sort_values("pop_score", ascending=False).head(3).itertuples()
            if r.pop_score >= 45]
    neg_gex = [r.ticker for r in df.itertuples()
               if r.GEX_M is not None and r.GEX_M < 0]
    # trend-day grinders: the MSFT-type runner pop can't see —
    # above VWAP, beating QQQ, elevated volume, up on the day
    gmask = ((df["vs_vwap_%"].fillna(0) > 0.3)
             & (df["rel_QQQ"].fillna(0) > 0.3)
             & (df["rvol"].fillna(0) > 1.3)
             & (df["pct_change"] > 1.0))
    grinders = df.loc[gmask, "ticker"].tolist()[:4]
    off_list = [f'{r["ticker"]} {r["chg_%"]:+.1f}%'
                for r in MOVERS_STATE["rows"] if not r["on_list"]][:3]
    # 🌙 carry watch: strong closes (last 45 min of the session only) —
    # at highs, above VWAP, volume sustained = follow-through candidates
    et_h = (datetime.utcnow().hour - 4) % 24
    et_now = dtime(et_h, datetime.utcnow().minute)
    carry = []
    if dtime(15, 15) <= et_now <= dtime(16, 0):
        cmask = ((df["dist_hod_%"] < 0.5)
                 & (df["vs_vwap_%"].fillna(0) > 0.2)
                 & (df["rvol"].fillna(0) > 1.3)
                 & (df["pct_change"] > 1.5))
        carry = df.loc[cmask, "ticker"].tolist()
        carry += [r["ticker"] for r in MOVERS_STATE["rows"]
                  if not r["on_list"] and r.get("dHOD_%") is not None
                  and r["dHOD_%"] < 0.5 and r["chg_%"] > 3][:3]
        carry = carry[:6]
    # 🌅 premarket: before the open, chg% (vs prev close, extended-hours
    # price) IS the premarket move for watchlist names
    pre = []
    if dtime(4, 0) <= et_now < dtime(9, 30):
        pmask = df["pct_change"].abs() >= 1.5
        pre = [f"{r.ticker} {r.pct_change:+.1f}%"
               for r in df.loc[pmask].itertuples()][:4]
        pre += [f'{r["ticker"]} {r["pre_%"]:+.1f}%'
                for r in MOVERS_STATE["rows"]
                if r.get("pre_%") is not None and abs(r["pre_%"]) >= 2
                and not r["on_list"]][:3]
    n_all = len(df)
    greens = int((df["pct_change"] > 0).sum())
    above_vw = int((df["vs_vwap_%"].fillna(-1) > 0).sum())
    breadth = f"🧭 Breadth: {greens}/{n_all} green · {above_vw}/{n_all} >VWAP"
    # bids thinning: book_press dropped meaningfully over the last ~30s —
    # early warning before a break, esp. if it's now also below neutral
    thin_mask = (df["book_drop"] >= 0.12) & (df["book_press"] < 0.55)
    thinning = [f'{r.ticker} {r.book_press:.2f}(-{r.book_drop:.2f})'
                for r in df.loc[thin_mask].itertuples()][:4]
    signals = "  |  ".join(filter(None, [
        ("🚨 HALTED: " + ", ".join(halted)) if halted else None,
        ("🧊 Bids thinning: " + ", ".join(thinning)) if thinning else None,
        ("🌅 Premarket: " + ", ".join(pre)) if pre else None,
        ("🌙 Carry watch (strong closes): " + ", ".join(carry))
        if carry else None,
        breadth,
        ("📈 Grinding: " + ", ".join(grinders)) if grinders else None,
        ("🔵 Coiling: " + ", ".join(coils)) if coils else "🔵 nothing coiled",
        ("⚡ Hot: " + ", ".join(pops)) if pops else "⚡ nothing popping",
        ("🌋 Neg-gamma: " + ", ".join(neg_gex)) if neg_gex else None,
        ("🌐 Off-list movers: " + ", ".join(off_list)) if off_list else None,
    ]))
    return (make_treemap(df), table.to_dict("records"), cols,
            f"⚡ DealerFlow Scanner v2 — {stamp}  |  {MACRO_STATE['txt']}  "
            f"(stocks {POLL_SECONDS}s / options ~{OPTIONS_POLL_SECONDS}s, "
            f"logging to {LOG_FILE})",
            signals, make_indexpacks(), cheap_rows, cheap_cols,
            mover_rows, mover_cols)


@app.callback(
    [Output("threepack", "figure"), Output("statsblock", "children"),
     Output("sel", "data"), Output("vprofile", "figure"),
     Output("tvchart", "src"), Output("candles", "figure"),
     Output("gexchange", "figure")],
    [Input("scanner", "active_cell"), Input("tick", "n_intervals"),
     Input("cd-int", "value")],
    [State("scanner", "derived_viewport_data"), State("sel", "data")],
)
def update_threepack(cell, _n, cd_int, viewport, sel):
    trig = (callback_context.triggered[0]["prop_id"]
            if callback_context.triggered else "")
    t = sel
    if "active_cell" in trig and cell and viewport:
        try:
            t = viewport[cell["row"]]["ticker"]
        except (IndexError, KeyError, TypeError):
            pass
    if not t:
        fig = go.Figure()
        fig.update_layout(title="Click a ticker row → its dealer pack",
                          height=400, **DARK)
        vp = go.Figure()
        vp.update_layout(title="Volume profile — click a ticker",
                         height=300, **DARK)
        gc = go.Figure()
        gc.update_layout(title="GEX Δ — click a ticker", height=300, **DARK)
        cdl = go.Figure()
        cdl.update_layout(title="Candles — click a ticker", height=300,
                          **DARK)
        return fig, "", None, vp, "", cdl, gc
    # only rebuild the iframe URL when the ticker changes, so the
    # 5s tick doesn't reload the chart and lose your drawings/zoom
    tv_src = ("https://s.tradingview.com/widgetembed/?symbol=" + t
              + "&interval=5&theme=dark&style=1&locale=en"
              + "&withdateranges=1&hide_side_toolbar=0")
    return (make_threepack(t), stats_block(t), t, make_vprofile(t),
            tv_src, make_candles(t, cd_int), make_gexchange(t))


@app.callback(
    Output("wl-status", "children"),
    [Input("wl-add", "n_clicks"), Input("wl-rm", "n_clicks")],
    [State("wl-ticker", "value"), State("wl-group", "value")],
    prevent_initial_call=True,
)
def manage_watchlist(_a, _r, ticker, group):
    trig = (callback_context.triggered[0]["prop_id"]
            if callback_context.triggered else "")
    if "wl-add" in trig:
        return add_ticker(ticker, group)
    if "wl-rm" in trig:
        return remove_ticker(ticker)
    return ""


if __name__ == "__main__":
    app.run(debug=False)
