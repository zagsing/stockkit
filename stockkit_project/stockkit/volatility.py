"""
volatility_forecaster.py
========================

Prévision de la VOLATILITÉ d'une action — la cible réellement prévisible.

Pourquoi la volatilité plutôt que le prix ?
  Les rendements sont quasi imprévisibles (marché efficient), MAIS leur
  AMPLITUDE est persistante : c'est le "volatility clustering". Une journée
  agitée annonce statistiquement d'autres journées agitées. C'est ce que
  capturent GARCH, EWMA (RiskMetrics) et HAR-RV.

Ce module compare un modèle ML à TROIS baselines de référence reconnues :
    1. Persistance   : vol de demain = vol d'aujourd'hui
    2. EWMA          : lissage exponentiel (RiskMetrics, lambda=0.94)
    3. HAR-RV        : régression sur vol hebdo / mensuelle / trimestrielle
                       (le benchmark standard, simple et redoutable)

⚠️ Honnêteté méthodologique : sur la volatilité, HAR et EWMA sont de TRÈS
   bons modèles. L'objectif n'est pas de les humilier mais de vérifier si le
   ML ajoute une valeur réelle. Souvent le gain est marginal — et c'est une
   information utile en soi. Ceci reste un outil d'analyse, pas un conseil
   d'investissement.

Dépendances :
    pip install yfinance pandas numpy plotly scikit-learn
    pip install xgboost   # optionnel

Exemple :
    from volatility_forecaster import VolatilityForecaster
    vf = VolatilityForecaster("TSLA", horizon=5)
    vf.run()
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover
    go = None

try:
    from xgboost import XGBRegressor
    _ML_BACKEND = "xgboost"
except ImportError:  # pragma: no cover
    from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor  # type: ignore
    _ML_BACKEND = "sklearn"

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

TRADING_DAYS = 252


# =============================================================================
#  Rapport
# =============================================================================
@dataclass
class VolReport:
    """Compare le ML aux baselines sur plusieurs pertes."""
    scores: pd.DataFrame          # une ligne par modèle : MAE, RMSE, QLIKE, corr
    best_model: str
    ml_beats_har: bool
    future: pd.DataFrame

    def summary(self) -> str:
        out = ["\n=== Prévision de volatilité — classement des modèles ===",
               self.scores.round(4).to_string(),
               f"\n  Meilleur modèle (RMSE) : {self.best_model}"]
        out.append("  → Le ML bat HAR : "
                    + ("✅ oui" if self.ml_beats_har else "❌ non (HAR suffit)"))
        return "\n".join(out)


# =============================================================================
#  Classe principale
# =============================================================================
class VolatilityForecaster:
    """
    Prévoit la volatilité réalisée sur les `horizon` prochains jours.

    Paramètres
    ----------
    ticker : str          Symbole boursier.
    horizon : int         Horizon de prévision en jours ouvrés (défaut 5).
    period : str          Profondeur d'historique yfinance.
    prices : DataFrame    (optionnel) données déjà chargées, colonnes
                          ['Date','Close']; évite un nouvel appel réseau.
    """

    def __init__(self, ticker: str, horizon: int = 5, period: str = "max",
                 prices: Optional[pd.DataFrame] = None):
        self.ticker = ticker.upper()
        self.horizon = horizon
        self.period = period
        self.data: Optional[pd.DataFrame] = None
        self._external_prices = prices

    # ------------------------------------------------------------------ #
    #  1. Données + volatilités réalisées (composantes HAR)
    # ------------------------------------------------------------------ #
    def prepare(self) -> pd.DataFrame:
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

        df["r"] = np.log(df["Close"]).diff()

        # Volatilités réalisées trailing (annualisées) = composantes HAR
        df["RV_w"] = self._ann_vol(df["r"], 5)     # ~ semaine
        df["RV_m"] = self._ann_vol(df["r"], 22)    # ~ mois
        df["RV_q"] = self._ann_vol(df["r"], 66)    # ~ trimestre

        # EWMA RiskMetrics (variance lissée, lambda = 0.94)
        df["RV_ewma"] = self._ewma_vol(df["r"], lam=0.94)

        # Variables ML additionnelles
        df["abs_r"] = df["r"].abs()
        df["vol_of_vol"] = df["RV_w"].rolling(22).std()
        df["volume_z"] = (
            (df["Volume"] - df["Volume"].rolling(22).mean())
            / df["Volume"].rolling(22).std()
        ) if "Volume" in df else 0.0

        # CIBLE : volatilité réalisée sur les `horizon` PROCHAINS jours
        fwd_var = (
            df["r"].pow(2)
            .rolling(self.horizon).mean()
            .shift(-self.horizon)
        )
        df["target_vol"] = np.sqrt(fwd_var * TRADING_DAYS)

        self.data = df
        return df

    @staticmethod
    def _ann_vol(r: pd.Series, window: int) -> pd.Series:
        return r.rolling(window).std() * np.sqrt(TRADING_DAYS)

    @staticmethod
    def _ewma_vol(r: pd.Series, lam: float = 0.94) -> pd.Series:
        var = r.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
        return np.sqrt(var * TRADING_DAYS)

    # ------------------------------------------------------------------ #
    #  2. Évaluation : ML vs persistance / EWMA / HAR
    # ------------------------------------------------------------------ #
    def evaluate(self, n_splits: int = 5) -> VolReport:
        if self.data is None:
            self.prepare()
        feat_cols = ["RV_w", "RV_m", "RV_q", "RV_ewma",
                     "abs_r", "vol_of_vol", "volume_z"]
        d = self.data.dropna(subset=feat_cols + ["target_vol"]).reset_index(drop=True)

        X = d[feat_cols].values
        y = d["target_vol"].values
        har_X = d[["RV_w", "RV_m", "RV_q"]].values

        tscv = TimeSeriesSplit(n_splits=n_splits)
        collect = {m: {"pred": [], "true": []}
                   for m in ["Persistance", "EWMA", "HAR", f"ML ({_ML_BACKEND})"]}

        for tr, te in tscv.split(X):
            yt = y[te]
            # 1) Persistance : la vol trailing de même horizon (~RV_w pour 5j)
            collect["Persistance"]["pred"].extend(d["RV_w"].values[te])
            # 2) EWMA
            collect["EWMA"]["pred"].extend(d["RV_ewma"].values[te])
            # 3) HAR (régression linéaire sur 3 composantes)
            har = LinearRegression().fit(har_X[tr], y[tr])
            collect["HAR"]["pred"].extend(har.predict(har_X[te]))
            # 4) ML
            ml = self._new_model().fit(X[tr], y[tr])
            collect[f"ML ({_ML_BACKEND})"]["pred"].extend(ml.predict(X[te]))
            for m in collect:
                collect[m]["true"].extend(yt)

        rows = []
        for name, v in collect.items():
            p, t = np.array(v["pred"]), np.array(v["true"])
            rows.append({
                "model": name,
                "MAE": mean_absolute_error(t, p),
                "RMSE": np.sqrt(mean_squared_error(t, p)),
                "QLIKE": self._qlike(t, p),      # perte propre aux variances
                "corr": np.corrcoef(t, p)[0, 1],
            })
        scores = pd.DataFrame(rows).set_index("model").sort_values("RMSE")

        best = scores.index[0]
        ml_rmse = scores.loc[f"ML ({_ML_BACKEND})", "RMSE"]
        har_rmse = scores.loc["HAR", "RMSE"]

        future = self._forecast_future(d, feat_cols)
        return VolReport(scores=scores, best_model=best,
                         ml_beats_har=bool(ml_rmse < har_rmse), future=future)

    @staticmethod
    def _qlike(true_vol, pred_vol):
        """QLIKE sur variances : pénalise correctement la sous-estimation du risque."""
        tv = np.clip(true_vol ** 2, 1e-8, None)
        pv = np.clip(pred_vol ** 2, 1e-8, None)
        return float(np.mean(tv / pv - np.log(tv / pv) - 1))

    def _new_model(self):
        if _ML_BACKEND == "xgboost":
            return XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03,
                                subsample=0.8, colsample_bytree=0.8, random_state=42)
        return XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03,
                            subsample=0.8, random_state=42)

    def _forecast_future(self, d, feat_cols) -> pd.DataFrame:
        """Vol prévue pour le prochain horizon, par chaque modèle (point unique)."""
        last = d[feat_cols].iloc[-1:].values
        ml = self._new_model().fit(d[feat_cols].values, d["target_vol"].values)
        har = LinearRegression().fit(
            d[["RV_w", "RV_m", "RV_q"]].values, d["target_vol"].values)
        ref_date = pd.to_datetime(d["Date"].iloc[-1]) + pd.tseries.offsets.BDay(self.horizon)
        return pd.DataFrame([{
            "Date_cible": ref_date.date(),
            "horizon_j": self.horizon,
            "vol_Persistance": float(d["RV_w"].iloc[-1]),
            "vol_EWMA": float(d["RV_ewma"].iloc[-1]),
            "vol_HAR": float(har.predict(d[["RV_w", "RV_m", "RV_q"]].iloc[-1:].values)[0]),
            "vol_ML": float(ml.predict(last)[0]),
        }])

    # ------------------------------------------------------------------ #
    #  3. Visualisation
    # ------------------------------------------------------------------ #
    def plot(self):
        if go is None:
            raise ImportError("plotly requis : pip install plotly")
        if self.data is None:
            self.prepare()
        d = self.data
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d["Date"], y=d["target_vol"],
                                 name="Vol réalisée (réelle)", line=dict(width=1)))
        fig.add_trace(go.Scatter(x=d["Date"], y=d["RV_ewma"],
                                 name="EWMA", line=dict(width=1, color="orange")))
        fig.add_trace(go.Scatter(x=d["Date"], y=d["RV_m"],
                                 name="HAR (mens.)", line=dict(width=1, color="crimson")))
        fig.update_layout(
            title=f"{self.ticker} — Volatilité annualisée (horizon {self.horizon}j)",
            yaxis_title="Volatilité annualisée", height=500)
        fig.show()
        return fig

    # ------------------------------------------------------------------ #
    #  Orchestrateur
    # ------------------------------------------------------------------ #
    def run(self, show_plot: bool = True) -> VolReport:
        print(f"▶  Volatilité de {self.ticker} (horizon {self.horizon}j)")
        self.prepare()
        if show_plot:
            self.plot()
        report = self.evaluate()
        print(report.summary())
        print("\nPrévision pour le prochain horizon :")
        print(report.future.to_string(index=False))
        cur = float(self.data["RV_w"].dropna().iloc[-1])
        print(f"\nLecture : une vol annualisée de {cur:.0%} ≈ "
              f"{cur/np.sqrt(TRADING_DAYS):.1%} de variation quotidienne typique.")
        return report


if __name__ == "__main__":
    import sys
    symbol = sys.argv[1] if len(sys.argv) > 1 else "TSLA"
    VolatilityForecaster(symbol, horizon=5).run()
