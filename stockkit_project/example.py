"""
example.py — Démonstration de stockkit.

Lancer :   python example.py TSLA
"""

import sys

from stockkit import StockPipeline, StockAnalyzer, GarchForecaster, PositionSizer


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "TSLA"

    # === Option A : tout-en-un ===============================================
    # Analyse + dashboard + prévision vol + GARCH + dimensionnement, en 1 appel.
    StockPipeline(ticker).run(
        equity=25_000,            # capital ; retire-le pour ne pas dimensionner
        horizon=10,               # jours ouvrés à prévoir
        target_vol=0.15,          # vol cible du portefeuille (15 %/an)
        expected_annual_return=0.10,   # hypothèse pour Kelly (optionnel)
        show_dashboard=True,      # graphique interactif Plotly
        backtest=True,            # compare vol targeting vs buy & hold (frais inclus)
    )

    # === Option B : composant par composant ==================================
    # Décommente ce dont tu as besoin.
    #
    # sa = StockAnalyzer(ticker); sa.fetch_prices(); sa.add_indicators()
    # sa.plot_dashboard()
    #
    # gf = GarchForecaster(ticker, horizon=10, model="EGARCH")  # effet de levier
    # fc = gf.run()
    #
    # ps = PositionSizer.from_garch(fc, equity=25_000,
    #                               price=float(sa.prices['Close'].iloc[-1]))
    # ps.report()


if __name__ == "__main__":
    main()
