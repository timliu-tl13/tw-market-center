import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from track_active_etf_holdings import run_active_etf_pipeline

if __name__ == "__main__":
    run_active_etf_pipeline(run_backtest=True)
