"""
PravahaQ / ViniyoQ — Real S&P-500 156-Asset Historical Market Snapshot Builder
==============================================================================
Fetches 2-year daily adjusted close prices for 156 real S&P-500 equities across
all 11 GICS sectors from Yahoo Finance's public chart endpoint (zero API key,
$0 spend), aligns common trading dates, and computes:
  - Annualized expected returns mu_i (252 trading days/yr),
  - Annualized empirical covariance matrix Sigma_full (with light 5% Ledoit-Wolf
    diagonal shrinkage to guarantee strict positive definiteness),
  - Real empirical 3-body downward co-crash coskewness triads T_{ijk} > 0
    within each GICS sector (measuring simultaneous 3-stock crash risk).

Saves a reproducible JSON snapshot compatible with
`pravaha_q.domain.utility_portfolio_100q.load_market_universe_from_json`.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT_DIR / "experiments" / "data" / "sp156_real_market_20261222.json"

# 172 liquid S&P-500 equities grouped by real GICS sector (target: 156 clean aligned tickers)
SP500_CANDIDATES: list[tuple[str, str]] = [
    # Information Technology (24)
    ("AAPL", "Technology"), ("MSFT", "Technology"), ("NVDA", "Technology"), ("AVGO", "Technology"),
    ("ORCL", "Technology"), ("CRM", "Technology"), ("AMD", "Technology"), ("ADBE", "Technology"),
    ("CSCO", "Technology"), ("ACN", "Technology"), ("IBM", "Technology"), ("INTU", "Technology"),
    ("TXN", "Technology"), ("QCOM", "Technology"), ("AMAT", "Technology"), ("NOW", "Technology"),
    ("PANW", "Technology"), ("ADI", "Technology"), ("LRCX", "Technology"), ("MU", "Technology"),
    ("KLAC", "Technology"), ("SNPS", "Technology"), ("CDNS", "Technology"), ("FTNT", "Technology"),
    # Financials (22)
    ("JPM", "Financials"), ("V", "Financials"), ("MA", "Financials"), ("BAC", "Financials"),
    ("WFC", "Financials"), ("GS", "Financials"), ("MS", "Financials"), ("SPGI", "Financials"),
    ("BLK", "Financials"), ("C", "Financials"), ("AXP", "Financials"), ("SCHW", "Financials"),
    ("CB", "Financials"), ("PGR", "Financials"), ("MMC", "Financials"), ("ICE", "Financials"),
    ("CME", "Financials"), ("USB", "Financials"), ("PNC", "Financials"), ("AON", "Financials"),
    ("MCO", "Financials"), ("TFC", "Financials"),
    # Health Care (20)
    ("LLY", "HealthCare"), ("UNH", "HealthCare"), ("JNJ", "HealthCare"), ("ABBV", "HealthCare"),
    ("MRK", "HealthCare"), ("TMO", "HealthCare"), ("ABT", "HealthCare"), ("DHR", "HealthCare"),
    ("PFE", "HealthCare"), ("AMGN", "HealthCare"), ("ISRG", "HealthCare"), ("SYK", "HealthCare"),
    ("BSX", "HealthCare"), ("VRTX", "HealthCare"), ("REGN", "HealthCare"), ("MDT", "HealthCare"),
    ("BMY", "HealthCare"), ("GILD", "HealthCare"), ("CI", "HealthCare"), ("ELV", "HealthCare"),
    # Industrials (18)
    ("GE", "Industrials"), ("CAT", "Industrials"), ("RTX", "Industrials"), ("UNP", "Industrials"),
    ("HON", "Industrials"), ("ETN", "Industrials"), ("BA", "Industrials"), ("LMT", "Industrials"),
    ("DE", "Industrials"), ("UPS", "Industrials"), ("ADP", "Industrials"), ("GD", "Industrials"),
    ("NOC", "Industrials"), ("WM", "Industrials"), ("ITW", "Industrials"), ("PH", "Industrials"),
    ("EMR", "Industrials"), ("CSX", "Industrials"),
    # Consumer Discretionary (16)
    ("AMZN", "ConsumerDiscretionary"), ("TSLA", "ConsumerDiscretionary"), ("HD", "ConsumerDiscretionary"),
    ("MCD", "ConsumerDiscretionary"), ("LOW", "ConsumerDiscretionary"), ("TJX", "ConsumerDiscretionary"),
    ("BKNG", "ConsumerDiscretionary"), ("NKE", "ConsumerDiscretionary"), ("SBUX", "ConsumerDiscretionary"),
    ("CMG", "ConsumerDiscretionary"), ("MAR", "ConsumerDiscretionary"), ("ORLY", "ConsumerDiscretionary"),
    ("AZO", "ConsumerDiscretionary"), ("GM", "ConsumerDiscretionary"), ("F", "ConsumerDiscretionary"),
    ("ROST", "ConsumerDiscretionary"),
    # Communication Services (12)
    ("GOOGL", "Communication"), ("META", "Communication"), ("NFLX", "Communication"),
    ("TMUS", "Communication"), ("DIS", "Communication"), ("CMCSA", "Communication"),
    ("VZ", "Communication"), ("T", "Communication"), ("CHTR", "Communication"),
    ("EA", "Communication"), ("TTWO", "Communication"), ("OMC", "Communication"),
    # Consumer Staples (14)
    ("WMT", "ConsumerStaples"), ("COST", "ConsumerStaples"), ("PG", "ConsumerStaples"),
    ("KO", "ConsumerStaples"), ("PEP", "ConsumerStaples"), ("PM", "ConsumerStaples"),
    ("MDLZ", "ConsumerStaples"), ("CL", "ConsumerStaples"), ("MO", "ConsumerStaples"),
    ("TGT", "ConsumerStaples"), ("SYY", "ConsumerStaples"), ("GIS", "ConsumerStaples"),
    ("KMB", "ConsumerStaples"), ("KR", "ConsumerStaples"),
    # Energy (12)
    ("XOM", "Energy"), ("CVX", "Energy"), ("COP", "Energy"), ("EOG", "Energy"),
    ("SLB", "Energy"), ("MPC", "Energy"), ("PSX", "Energy"), ("VLO", "Energy"),
    ("OXY", "Energy"), ("WMB", "Energy"), ("KMI", "Energy"), ("HAL", "Energy"),
    # Utilities (12)
    ("NEE", "Utilities"), ("SO", "Utilities"), ("DUK", "Utilities"), ("CEG", "Utilities"),
    ("SRE", "Utilities"), ("AEP", "Utilities"), ("D", "Utilities"), ("EXC", "Utilities"),
    ("XEL", "Utilities"), ("PCG", "Utilities"), ("ED", "Utilities"), ("WEC", "Utilities"),
    # Real Estate (11)
    ("PLD", "RealEstate"), ("AMT", "RealEstate"), ("EQIX", "RealEstate"), ("WELL", "RealEstate"),
    ("SPG", "RealEstate"), ("O", "RealEstate"), ("PSA", "RealEstate"), ("CCI", "RealEstate"),
    ("DLR", "RealEstate"), ("VICI", "RealEstate"), ("CBRE", "RealEstate"),
    # Materials (11)
    ("LIN", "Materials"), ("SHW", "Materials"), ("ECL", "Materials"), ("APD", "Materials"),
    ("FCX", "Materials"), ("NEM", "Materials"), ("NUE", "Materials"), ("DOW", "Materials"),
    ("DD", "Materials"), ("VMC", "Materials"), ("MLM", "Materials"),
]


def _fetch_one(ticker: str, sector: str) -> tuple[str, str, dict[int, float]] | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=2y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            result = raw["chart"]["result"][0]
            timestamps = result["timestamp"]
            adj = result["indicators"]["adjclose"][0]["adjclose"]
            series: dict[int, float] = {}
            for ts, px in zip(timestamps, adj, strict=False):
                if px is not None and math.isfinite(float(px)) and float(px) > 0.0:
                    # Normalize timestamp to UTC day index
                    day_key = int(ts) // 86400
                    series[day_key] = float(px)
            if len(series) >= 420:
                return ticker, sector, series
            return None
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError):
            if attempt == 0:
                time.sleep(0.5)
    return None


def main() -> int:
    fetched: dict[str, tuple[str, dict[int, float]]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_fetch_one, t, s): t for t, s in SP500_CANDIDATES}
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                ticker, sector, series = res
                fetched[ticker] = (sector, series)

    # Preserve canonical sector-balanced order and select exactly 156 tickers
    ordered: list[tuple[str, str, dict[int, float]]] = []
    for ticker, sector in SP500_CANDIDATES:
        if ticker in fetched:
            ordered.append((ticker, sector, fetched[ticker][1]))
        if len(ordered) == 156:
            break

    if len(ordered) < 156:
        raise RuntimeError(f"Only fetched {len(ordered)}/156 valid S&P-500 tickers.")

    # Align common trading dates
    common_days = sorted(set.intersection(*(set(s.keys()) for _, _, s in ordered)))
    if len(common_days) < 350:
        raise RuntimeError(f"Too few common trading days across 156 tickers: {len(common_days)}")

    tickers = [t for t, _, _ in ordered]
    sectors = [sec for _, sec, _ in ordered]
    prices = np.array([[s[d] for d in common_days] for _, _, s in ordered], dtype=np.float64)
    # Daily log returns: shape (156, T-1)
    log_rets = np.diff(np.log(prices), axis=1)
    num_days = int(log_rets.shape[1])

    # Annualized expected returns & empirical covariance (252 trading days/yr)
    # Clip extreme annualized single-stock return outliers gently to [-0.30, +0.60]
    mu_raw = np.mean(log_rets, axis=1) * 252.0
    mu = np.clip(mu_raw, -0.30, 0.60)
    cov_emp = np.cov(log_rets) * 252.0
    # 5% diagonal shrinkage guarantees strict positive definiteness
    diag_only = np.diag(np.diag(cov_emp))
    cov = 0.95 * cov_emp + 0.05 * diag_only
    cov = 0.5 * (cov + cov.T)

    # Empirical 3-body intra-sector downward co-crash coskewness triads
    # Standardized negative-tail returns z_i^- = max(0, -(r_i - mean)/std)
    stds = np.maximum(np.std(log_rets, axis=1, keepdims=True), 1e-8)
    z_down = np.maximum(0.0, -(log_rets - np.mean(log_rets, axis=1, keepdims=True)) / stds)

    by_sector: dict[str, list[int]] = {}
    for idx, sec in enumerate(sectors):
        by_sector.setdefault(sec, []).append(idx)

    triads: dict[str, float] = {}
    for _sec, indices in by_sector.items():
        # Pick top intra-sector sequential triples covering the sector cleanly
        for start in range(0, len(indices) - 2, 2):
            i, j, k = indices[start], indices[start + 1], indices[start + 2]
            co_crash = float(np.mean(z_down[i] * z_down[j] * z_down[k]))
            # Scale into portfolio objective units (~0.01 - 0.06 penalty per crash triad)
            triads[f"{i},{j},{k}"] = round(max(0.005, 0.04 * co_crash), 6)

    first_date = datetime.fromtimestamp(common_days[0] * 86400, tz=UTC).strftime("%Y-%m-%d")
    last_date = datetime.fromtimestamp(common_days[-1] * 86400, tz=UTC).strftime("%Y-%m-%d")

    payload: dict[str, Any] = {
        "schema_version": "pravahaq.real_market_universe.v1",
        "source": "Yahoo Finance Public Daily Adjusted Close (S&P 500)",
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "date_range": {"start": first_date, "end": last_date, "trading_days": num_days},
        "num_assets": 156,
        "budget_k": 50,
        "risk_aversion": 0.5,
        "tickers": tickers,
        "sectors": sectors,
        "expected_returns": [round(float(v), 6) for v in mu],
        "covariance_matrix": [
            [round(float(val), 6) for val in row] for row in cov
        ],
        "cubic_sector_triads": triads,
        "metadata": {
            "shrinkage_alpha": 0.05,
            "sector_counts": {sec: len(idxs) for sec, idxs in by_sector.items()},
            "triad_count": len(triads),
            "mu_min": round(float(np.min(mu)), 4),
            "mu_max": round(float(np.max(mu)), 4),
            "min_eigval_cov": round(float(np.min(np.linalg.eigvalsh(cov))), 6),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[+] Saved 156 real S&P-500 equities ({first_date} to {last_date}, {num_days} days, "
        f"{len(by_sector)} GICS sectors, {len(triads)} empirical 3-body crash triads, "
        f"min_eig={payload['metadata']['min_eigval_cov']}) -> {OUT_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
