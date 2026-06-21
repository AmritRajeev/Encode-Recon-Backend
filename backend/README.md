# Reckon — Portfolio Optimization backend

The compute half of the old Dash notebook, with the UI removed. It runs the
D-Wave CQM quantum optimization + Monte Carlo VaR + simulated smart-contract
gate and returns JSON. The React app (`reckon--i3`) renders the UI natively.

## Run

```bash
cd backend
pip install -r requirements.txt
python app.py
# serves http://127.0.0.1:5001
```

The first launch downloads ~6 years of daily closes from Yahoo Finance. If that
fails (offline / rate-limited), it automatically falls back to a deterministic
synthetic dataset, and the response sets `"offlineMode": true`.

## API

### `POST /api/optimize`

Request body:

```json
{ "budget": 1000, "maxVar": 8.0 }
```

Response:

```json
{
  "status": "EXECUTED",            // or "REJECTED" when VaR exceeds the cap
  "budget": 1000.0,
  "maxVar": 8.0,
  "calculatedVar": 6.42,           // 95% Monte Carlo VaR, %
  "totalDeployed": 980.0,
  "utilisationPct": 98.0,
  "allocations": [                 // non-zero holdings, largest first
    { "symbol": "AAPL", "value": 340.0, "shares": 2 }
  ],
  "scenario": {
    "bins": [ { "x": -12.3, "count": 5 } ],   // density curve points
    "mean": 2.1,
    "varX": -6.42                  // VaR line position on the x-axis
  },
  "txLogs": "[...] on-chain execution log text",
  "offlineMode": false
}
```

### `GET /api/health`

```json
{ "ok": true, "offlineMode": false, "stocks": 34 }
```

## Frontend wiring

The Next.js app reads the base URL from `NEXT_PUBLIC_OPTIMIZER_URL`
(defaults to `http://127.0.0.1:5001`). Set it in `reckon--i3/.env.local` if you
host this service elsewhere.
