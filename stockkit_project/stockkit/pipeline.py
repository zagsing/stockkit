"""
pipeline.py — Orchestrateur de bout en bout.

Enchaîne les quatre briques du projet sur un seul ticker, en ne chargeant les
données qu'UNE fois :

    données → indicateurs/dashboard → prévision vol (HAR/EWMA/ML)
            → GARCH (vol + intervalles de confiance) → dimensionnement

⚠️ Outil d'analyse, pas un conseil en investissement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .analyzer import StockAnalyzer
from .volatility import VolatilityForecaster, VolReport
from .garch import GarchForecaster, GarchForecast
from .sizing import PositionSizer
from .backtest import Backtester, BacktestResult


@dataclass
class PipelineResult:
    """Résultat consolidé d'une exécution complète."""
    ticker: str
    last_price: float
    vol_report: VolReport
    garch: GarchForecast
    sizing: Optional[pd.DataFrame] = None
    backtest: Optional[BacktestResult] = None

    def summary(self) -> str:
        s = self.garch.annualized_summary
        lines = [
            f"\n========== SYNTHÈSE — {self.ticker} ==========",
            f"  Dernier cours        : {self.last_price:,.2f} $",
            f"  Meilleur modèle vol  : {self.vol_report.best_model}",
            f"  Vol prévue (GARCH)   : {s['median']:.1%} "
            f"[IC90% {s['low']:.1%}–{s['high']:.1%}]",
        ]
        if self.sizing is not None:
            lines.append("  Dimensionnement      : voir tableau ci-dessus")
        lines.append("  ⚠️ Analyse, pas un conseil d'investissement.")
        return "\n".join(lines)


class StockPipeline:
    """
    Pipeline complet pour une action.

    Paramètres
    ----------
    ticker : str
    period : str          Profondeur d'historique yfinance.
    """

    def __init__(self, ticker: str, period: str = "max"):
        self.ticker = ticker.upper()
        self.period = period
        self.analyzer: Optional[StockAnalyzer] = None
        self.prices: Optional[pd.DataFrame] = None

    def run(self, equity: Optional[float] = None, price: Optional[float] = None,
            horizon: int = 10, target_vol: float = 0.15,
            expected_annual_return: Optional[float] = None,
            prices: Optional[pd.DataFrame] = None,
            show_dashboard: bool = True, conservative: bool = True,
            backtest: bool = False) -> PipelineResult:
        """
        Exécute tout le flux.

        equity : si fourni, calcule aussi le dimensionnement de position.
        prices : DataFrame ['Date','Close'(,'Volume')] déjà chargé (mode hors-ligne
                 / données maison) ; sinon téléchargement yfinance.
        conservative : dimensionne sur la borne haute de l'IC GARCH (prudent).
        """
        print(f"▶  Pipeline complet — {self.ticker}")

        # 1) Données + indicateurs + dashboard --------------------------------
        if prices is not None:
            self.prices = prices.copy()
            self.prices["Date"] = pd.to_datetime(self.prices["Date"])
        else:
            self.analyzer = StockAnalyzer(self.ticker, period=self.period)
            self.analyzer.fetch_prices()
            try:
                self.analyzer.fetch_revenue()
            except Exception as exc:  # revenus optionnels
                print(f"   (revenus indisponibles : {exc})")
            self.analyzer.add_indicators()
            self.prices = self.analyzer.prices
            if show_dashboard:
                try:
                    self.analyzer.plot_dashboard()
                except Exception as exc:
                    print(f"   (dashboard non affiché : {exc})")

        base = self.prices[[c for c in ("Date", "Close", "Volume")
                            if c in self.prices.columns]].copy()
        last_price = price or float(base["Close"].iloc[-1])

        # 2) Prévision de volatilité (HAR / EWMA / ML) ------------------------
        print("   • Comparaison des modèles de volatilité...")
        vf = VolatilityForecaster(self.ticker, horizon=horizon, prices=base)
        vol_report = vf.evaluate()
        print(vol_report.summary())

        # 3) GARCH (vol + intervalles de confiance) ---------------------------
        print("\n   • Modèle GARCH (incertitude)...")
        gf = GarchForecaster(self.ticker, horizon=horizon,
                             prices=base[["Date", "Close"]])
        garch_fc = gf.forecast()
        print(garch_fc.summary())

        # 4) Dimensionnement de position --------------------------------------
        sizing_df = None
        if equity:
            print("   • Dimensionnement de position...")
            ps = PositionSizer.from_garch(
                garch_fc, equity=equity, price=last_price,
                target_vol=target_vol, conservative=conservative)
            sizing_df = ps.report(expected_annual_return=expected_annual_return)

        # 5) Backtest (optionnel) ---------------------------------------------
        bt_result = None
        if backtest:
            print("\n   • Backtest (vol targeting vs buy & hold)...")
            bt = Backtester(base[["Date", "Close"]], target_vol=target_vol)
            bt_result = bt.run()
            print(bt_result.summary())

        result = PipelineResult(
            ticker=self.ticker, last_price=last_price,
            vol_report=vol_report, garch=garch_fc, sizing=sizing_df,
            backtest=bt_result)
        print(result.summary())
        return result
