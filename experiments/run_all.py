"""Master entry point to run all optimization and backtest experiments."""

from __future__ import annotations

import json
from pathlib import Path

from exp1_convergence import run_exp1
from exp2_kkt_alm import run_exp2
from exp3_backtest import run_exp3


def main() -> None:
    print("=== Running Experiment 1: Conditioning & Risk Parity Convergence ===")
    r1 = run_exp1()
    print("=== Running Experiment 2: KKT, ALM & Efficient Frontier ===")
    r2 = run_exp2()
    print("=== Running Experiment 3: A-Share ETF Out-of-Sample Backtest ===")
    r3 = run_exp3()

    summary = {"exp1": r1, "exp2": r2, "exp3": r3}
    out_path = Path(__file__).resolve().parents[1] / "report" / "all_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"All experiments complete. Summary saved to {out_path}")


if __name__ == "__main__":
    main()
