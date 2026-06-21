"""
Reckon — Portfolio Optimization backend.

This is the compute half of the old Dash notebook
(`Portfolio_Optimization_encode.ipynb`), with the Dash/Plotly UI stripped out.
It loads market data, runs the D-Wave CQM quantum optimization + Monte Carlo
VaR stress test + the simulated smart-contract gate, and exposes the result as
JSON over a small Flask API so the React frontend can render the UI natively.

Run:
    pip install -r requirements.txt
    python app.py
    # serves http://127.0.0.1:5001

Endpoint:
    POST /api/optimize   { "budget": 1000, "maxVar": 8.0 }  ->  see schema below
    GET  /api/health
"""

import datetime
import hashlib
import time
from itertools import product

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

# D-Wave local quantum/classical samplers
import dimod
from dimod import ConstrainedQuadraticModel, Integer, quicksum
from dwave.samplers import SimulatedAnnealingSampler

try:
    import yfinance as yf
except Exception:  # yfinance optional — we fall back to synthetic data
    yf = None


# ==========================================
# 1. CORE DATA PIPELINE (YFINANCE + FALLBACK)
# ==========================================
STOCKS = [
    "GOOGL", "AAPL", "NFLX", "AMZN", "LMT", "MSFT", "INTC", "IBM", "QCOM", "MU",
    "AVGO", "LLY", "DELL", "CVX", "XOM", "JPM", "MS", "WFC", "PEP", "BRK-B", "T",
    "JNJ", "UBER", "NVDA", "TSLA", "RTX", "F", "BAC", "BA", "C", "PFE", "ACHR",
    "META", "AMD",
]


def load_market_data():
    """Return (expected_returns, cov_matrix, raw_prices, offline_mode)."""
    print("Attempting to load real historical data from Yahoo Finance...")
    start_date = datetime.datetime(2020, 1, 10)
    end_date = datetime.datetime(2026, 6, 19)

    try:
        if yf is None:
            raise RuntimeError("yfinance not installed")
        df_data = yf.download(STOCKS, start=start_date, end=end_date)["Close"]
        if df_data.empty or len(df_data.columns) < len(STOCKS):
            raise ValueError("Incomplete data downloaded.")

        returns = df_data.pct_change().dropna()
        expected_returns = {s: float(returns[s].mean() * 21) for s in STOCKS}
        cov_matrix = returns.cov() * 21
        raw_prices = {s: float(df_data.iloc[-1][s]) for s in STOCKS}
        print("✓ Successfully loaded live historical stock datasets.")
        return expected_returns, cov_matrix, raw_prices, False

    except Exception as e:
        print(f"\n[!] Live data unavailable ({e}). Switching to offline synthetic mode...")
        np.random.seed(42)
        raw_prices = {
            "GOOGL": 2700.0, "AAPL": 170.0, "NFLX": 540.0, "AMZN": 3300.0,
            "LMT": 390.0, "MSFT": 310.0, "INTC": 50.0, "IBM": 135.0, "JPM": 155.0,
            "MS": 95.0, "WFC": 50.0, "PEP": 165.0, "BRK-B": 300.0, "T": 25.0,
            "JNJ": 165.0, "UBER": 42.0,
        }
        expected_returns = {s: float(np.random.uniform(0.01, 0.08)) for s in STOCKS}
        random_matrix = np.random.randn(len(STOCKS), len(STOCKS)) * 0.05
        cov_matrix_raw = np.dot(random_matrix, random_matrix.T) + np.eye(len(STOCKS)) * 0.001
        cov_matrix = pd.DataFrame(cov_matrix_raw, index=STOCKS, columns=STOCKS)
        print("✓ Offline fallback synthetic environment established.")
        return expected_returns, cov_matrix, raw_prices, True


EXPECTED_RETURNS, COV_MATRIX, RAW_PRICES, OFFLINE_MODE = load_market_data()


# ==========================================
# 2. SIMULATED SMART CONTRACT
# ==========================================
class SimulatedSmartContractVault:
    def __init__(self):
        self.address = "0x7F8C9...B21a"

    def generate_tx_hash(self, data):
        return "0x" + hashlib.sha256((str(data) + str(time.time())).encode()).hexdigest()

    def execute_rebalance(self, allocated_shares, calculated_var, max_allowed_var):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        tx_hash = self.generate_tx_hash(allocated_shares)

        log_entry = f"[{timestamp}] [TX: {tx_hash}]\n"
        log_entry += f"--> CALL: Vault.rebalancePortfolio(weights, {calculated_var:.2f}% VaR)\n"

        if calculated_var > max_allowed_var:
            log_entry += "--> [ERROR] Execution REJECTED. \n"
            log_entry += (
                f"--> REASON: Monte Carlo VaR ({calculated_var:.2f}%) exceeds hardcoded "
                f"safety limit ({max_allowed_var:.2f}%).\n"
            )
            log_entry += "--> ACTION: Retail user capital protected from extreme volatility.\n"
            status = "REJECTED"
        else:
            log_entry += "--> [SUCCESS] Execution ACCEPTED.\n"
            log_entry += "--> ACTION: On-chain DEX Router triggered. Portfolio actively rebalanced.\n"
            status = "EXECUTED"

        log_entry += "-" * 70 + "\n"
        return status, log_entry


vault_contract = SimulatedSmartContractVault()


# ==========================================
# 3. CORE OPTIMIZATION PIPELINE
# ==========================================
def run_quantum_pipeline(budget, max_var_limit):
    time.sleep(1.2)
    share_interval = 1.0
    cqm = ConstrainedQuadraticModel()

    x = {}
    for s in STOCKS:
        max_shares = int(budget // (RAW_PRICES.get(s, 100) * share_interval))
        if max_shares < 2:
            max_shares = 2
        x[s] = Integer(f"shares_{s}", lower_bound=0, upper_bound=max_shares)

    risk_obj = sum(
        (x[s1] * RAW_PRICES.get(s1, 100) * x[s2] * RAW_PRICES.get(s2, 100) * COV_MATRIX.loc[s1, s2])
        for s1, s2 in product(STOCKS, STOCKS)
    )
    return_obj = sum(x[s] * RAW_PRICES.get(s, 100) * EXPECTED_RETURNS.get(s, 0.05) for s in STOCKS)

    cqm.set_objective(1.0 * risk_obj - 1.0 * return_obj)
    cqm.add_constraint(
        quicksum(x[s] * RAW_PRICES.get(s, 100) for s in STOCKS) <= budget, label="budget"
    )

    bqm, invert = dimod.cqm_to_bqm(cqm)
    sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample(bqm, num_reads=500)

    best_sample = {k: int(v) for k, v in sampleset.first.sample.items()}
    decoded = invert(best_sample)

    allocated_value = {}
    allocated_shares = {}
    total_spent = 0
    for s in STOCKS:
        shares = int(decoded.get(f"shares_{s}", 0))
        val = shares * RAW_PRICES.get(s, 100)
        allocated_value[s] = val
        allocated_shares[s] = shares
        total_spent += val

    weights = np.array([
        allocated_value[s] / total_spent if total_spent > 0 else 0 for s in STOCKS
    ])

    # --- MONTE CARLO STRESS TEST ---
    port_mean = np.sum([EXPECTED_RETURNS.get(s, 0.05) for s in STOCKS] * weights)
    port_std = np.sqrt(np.dot(weights.T, np.dot(COV_MATRIX.values, weights)))

    simulated_returns = np.random.normal(port_mean, port_std, 5000)
    var_95 = np.percentile(simulated_returns, 5)
    calculated_var_percentage = abs(var_95) * 100

    tx_status, tx_logs = vault_contract.execute_rebalance(
        allocated_value, calculated_var_percentage, max_var_limit
    )

    return {
        "allocated_value": allocated_value,
        "allocated_shares": allocated_shares,
        "total_spent": total_spent,
        "simulated_returns": simulated_returns,
        "calculated_var": calculated_var_percentage,
        "tx_logs": tx_logs,
        "status": tx_status,
    }


def build_response(budget, max_var_limit):
    """Run the pipeline and shape the result into a JSON-serializable dict."""
    result = run_quantum_pipeline(budget, max_var_limit)
    sim = result["simulated_returns"]

    # Allocations (non-zero only), sorted largest first.
    allocations = [
        {
            "symbol": s,
            "value": round(float(v), 2),
            "shares": int(result["allocated_shares"][s]),
        }
        for s, v in result["allocated_value"].items()
        if v > 0
    ]
    allocations.sort(key=lambda a: a["value"], reverse=True)

    # Scenario density: histogram of simulated returns (as %), ready to draw.
    counts, bin_edges = np.histogram(sim * 100, bins=45)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    scenario_bins = [
        {"x": round(float(c), 4), "count": int(n)} for c, n in zip(bin_centers, counts)
    ]

    return {
        "status": result["status"],
        "budget": float(budget),
        "maxVar": float(max_var_limit),
        "calculatedVar": round(float(result["calculated_var"]), 2),
        "totalDeployed": round(float(result["total_spent"]), 2),
        "utilisationPct": round(
            float(result["total_spent"] / budget * 100) if budget else 0.0, 1
        ),
        "allocations": allocations,
        "scenario": {
            "bins": scenario_bins,
            "mean": round(float(np.mean(sim * 100)), 4),
            "varX": round(float(-result["calculated_var"]), 4),
        },
        "txLogs": result["tx_logs"],
        "offlineMode": OFFLINE_MODE,
    }


# ==========================================
# 4. FLASK API
# ==========================================
app = Flask(__name__)


@app.after_request
def add_cors_headers(resp):
    # Allow the Next.js dev/prod frontend to call this service from the browser.
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "offlineMode": OFFLINE_MODE, "stocks": len(STOCKS)})


@app.route("/api/optimize", methods=["POST", "OPTIONS"])
def optimize():
    if request.method == "OPTIONS":
        return ("", 204)

    data = request.get_json(silent=True) or {}

    def _to_float(value, default):
        try:
            return float(str(value).replace(",", ""))
        except (TypeError, ValueError):
            return default

    budget = max(500.0, _to_float(data.get("budget"), 1000.0))
    max_var = max(0.5, _to_float(data.get("maxVar"), 8.0))

    try:
        return jsonify(build_response(budget, max_var))
    except Exception as e:  # surface failures as JSON rather than HTML 500s
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
