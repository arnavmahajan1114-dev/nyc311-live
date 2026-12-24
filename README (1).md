# NYC 311 live analytics
Real, daily-updated NYC complaint data: cleaning, SQL, statistical tests, forecasting, anomaly detection, clustering (K-Means, PCA), classification (three models) and an Excel report.

    pip install -r requirements.txt
    python pipeline.py        # live data
    python pipeline.py --demo # fake data, to test the code only

Data: NYC Open Data, "311 Service Requests from 2020 to Present".
Live page: Settings > Pages > branch main, folder /docs. The workflow refreshes it daily.

## Workflow
```mermaid
flowchart LR
  A[NYC Open Data API] --> B[Cleaning] --> C[SQL and statistics]
  B --> D[Forecast and anomalies]
  B --> E[Clustering]
  B --> F[ML models]
  C & D & E & F --> G[Dashboard and Excel]
  H[GitHub Actions, daily] -.-> A
```
