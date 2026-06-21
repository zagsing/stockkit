"""
garch_forecaster.py
===================

Prévision de volatilité par modèle GARCH — la référence académique, qui ajoute
ce que HAR/EWMA ne donnent pas : des INTERVALLES DE CONFIANCE.

Pourquoi GARCH ?
  GARCH modélise explicitement la variance conditionnelle : la vol de demain
  dépend du choc d'aujourd'hui (terme ARCH) ET de la vol d'hier (terme GARCH).
  EGARCH ajoute l'effet de levier : une baisse fait grimper la vol plus qu'une
  hausse de même ampleur (asymétrie observée sur les actions).
  Surtout, en simulant des milliers de trajectoires, on obtient une
  DISTRIBUTION de la vol future → des bandes de confiance, pas un point sec.

⚠️ Outil d'analyse de risque, pas un conseil d'investissement.

Dépendances :
    pip install yfinance arch pandas numpy plotly

Exemple :
    from garch_forecaster import GarchForecaster
    gf = GarchForecaster("TSLA", horizon=10)
    fc = gf.run()
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover
    go = None

from arch import arch_model

TRADING_DAYS = 252


@dataclass
class GarchForecast:
    """Résultat : trajectoire centrale de vol + bandes de confiance."""
    horizon: int
    dist: str
    aic: float
    persistence: float                 # alpha+beta : proximité de 1 = chocs durables
    forecast: pd.DataFrame             # par jour : vol médiane + bornes
    annualized_summary: dict           # vol annualisée sur tout l'horizon + CI

    def summary(self) -> str:
        s = self.annualized_summary
        return (
            f"\n=== GARCH ({self.dist}) — horizon {self.horizon} j ===\n"
            f"  AIC : {self.aic:,.1f}   |   persistance (α+β) : {self.persistence:.3f}\n"
            f"  Vol annualisée prévue : {s['median']:.1%}  "
            f"[IC90% : {s['low']:.1%} – {s['high']:.1%}]\n"
            f"  (persistance proche de 1 ⇒ les pics de vol se résorbent lentement)\n"
        )


class GarchForecaster:
    """
    Ajuste un GARCH/EGARCH et prévoit la vol avec incertitude.

    Paramètres
    ----------
    ticker : str
    horizon : int            Jours ouvrés à prévoir.
    model : str              'GARCH' ou 'EGARCH' (asymétrie / effet de levier).
    dist : str               Loi des résidus : 't' (queues épaisses) ou 'normal'.
    period : str
    prices : DataFrame       (optionnel) ['Date','Close'] déjà chargés.
    """

    def __init__(self, ticker: str, horizon: int = 10, model: str = "GARCH",
                 dist: str = "t", period: str = "max",
                 prices: Optional[pd.DataFrame] = None):
        self.ticker = ticker.upper()
        self.horizon = horizon
        self.model = model.upper()
        self.dist = dist
        self.period = period
        self._external_prices = prices
        self.returns: Optional[pd.Series] = None
        self.res = None

    # ------------------------------------------------------------------ #
    def _load_returns(self) -> pd.Series:
        if self._external_prices is not None:
            df = self._external_prices.copy()
        else:
            if yf is None:
                raise ImportError("yfinance requis : pip install yfinance")
            df = yf.Ticker(self.ticker).history(period=self.period)
            if df.empty:
                raise ValueError(f"Aucune donnée pour '{self.ticker}'.")
            df.reset_index(inplace=True)
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        # arch converge mieux sur des rendements en % (×100)
        r = (np.log(df["Close"]).diff() * 100).dropna()
        r.index = df["Date"].iloc[1:].values
        self.returns = r
        return r

    # ------------------------------------------------------------------ #
    def fit(self):
        if self.returns is None:
            self._load_returns()
        am = arch_model(self.returns, mean="Constant",
                        vol=self.model, p=1, o=(1 if self.model == "EGARCH" else 0),
                        q=1, dist=self.dist)
        self.res = am.fit(disp="off")
        return self.res

    # ------------------------------------------------------------------ #
    def forecast(self, simulations: int = 5000) -> GarchForecast:
        if self.res is None:
            self.fit()

        # Prévision par simulation → distribution de variance par jour
        fc = self.res.forecast(horizon=self.horizon, method="simulation",
                               simulations=simulations, reindex=False)
        # variances simulées : shape (1, simulations, horizon), en unités %²
        sim_var = fc.simulations.variances[-1]           # (simulations, horizon)
        sim_vol_daily = np.sqrt(sim_var) / 100.0         # vol quotidienne (décimal)

        # Bandes jour par jour (vol quotidienne annualisée)
        ann = sim_vol_daily * np.sqrt(TRADING_DAYS)
        q = np.percentile(ann, [5, 50, 95], axis=0)
        last_date = self.returns.index[-1]
        dates = pd.bdate_range(last_date, periods=self.horizon + 1)[1:]
        forecast_df = pd.DataFrame({
            "Date": dates,
            "vol_low5": q[0], "vol_median": q[1], "vol_high95": q[2],
        })

        # Vol annualisée AGRÉGÉE sur tout l'horizon (par trajectoire simulée)
        cum_var = sim_var.sum(axis=1) / 100.0 ** 2       # variance cumulée (décimal²)
        ann_path = np.sqrt(cum_var / self.horizon * TRADING_DAYS)
        summary = {
            "median": float(np.median(ann_path)),
            "low": float(np.percentile(ann_path, 5)),
            "high": float(np.percentile(ann_path, 95)),
        }

        params = self.res.params
        if self.model == "EGARCH":
            persistence = float(params.get("beta[1]", np.nan))
        else:
            persistence = float(params.get("alpha[1]", 0) + params.get("beta[1]", 0))

        return GarchForecast(
            horizon=self.horizon, dist=self.dist, aic=float(self.res.aic),
            persistence=persistence, forecast=forecast_df,
            annualized_summary=summary,
        )

    # ------------------------------------------------------------------ #
    def plot(self, fc: GarchForecast):
        if go is None:
            raise ImportError("plotly requis : pip install plotly")
        cond_vol = (self.res.conditional_volatility / 100.0
                    * np.sqrt(TRADING_DAYS))
        hist_dates = self.returns.index
        f = fc.forecast

        fig = go.Figure()
        # vol conditionnelle historique (estimée par GARCH)
        fig.add_trace(go.Scatter(x=hist_dates, y=cond_vol, name="Vol conditionnelle",
                                 line=dict(width=1, color="steelblue")))
        # bande de confiance future
        fig.add_trace(go.Scatter(x=f["Date"], y=f["vol_high95"], name="IC95% haut",
                                 line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=f["Date"], y=f["vol_low5"], name="IC90%",
                                 fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(214,39,40,0.2)"))
        fig.add_trace(go.Scatter(x=f["Date"], y=f["vol_median"], name="Vol prévue (médiane)",
                                 line=dict(width=2, color="crimson")))
        fig.update_layout(
            title=f"{self.ticker} — {self.model}({self.dist}) : vol annualisée + IC",
            yaxis_title="Volatilité annualisée", height=520)
        fig.show()
        return fig

    # ------------------------------------------------------------------ #
    def run(self, show_plot: bool = True) -> GarchForecast:
        print(f"▶  GARCH pour {self.ticker}")
        self.fit()
        fc = self.forecast()
        print(fc.summary())
        print("Détail jour par jour (vol annualisée) :")
        print(fc.forecast.assign(
            vol_median=lambda d: (d.vol_median * 100).round(1),
            vol_low5=lambda d: (d.vol_low5 * 100).round(1),
            vol_high95=lambda d: (d.vol_high95 * 100).round(1),
        ).rename(columns={"vol_median": "med%", "vol_low5": "bas%",
                          "vol_high95": "haut%"}).to_string(index=False))
        if show_plot:
            self.plot(fc)
        return fc


if __name__ == "__main__":
    import sys
    symbol = sys.argv[1] if len(sys.argv) > 1 else "TSLA"
    GarchForecaster(symbol, horizon=10, model="GARCH").run()
