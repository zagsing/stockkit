"""
stock_analyzer.py
=================

Outil réutilisable d'extraction, de visualisation et de prévision de données
boursières pour N'IMPORTE QUELLE action.

Inspiré du projet final IBM "Python Project for Data Science", mais généralisé
et industrialisé :
  - n'importe quel ticker (au lieu d'un symbole codé en dur) ;
  - revenus issus des états financiers yfinance (au lieu d'un scraping d'URL figée) ;
  - dashboard interactif enrichi (moyennes mobiles, RSI, volatilité) ;
  - module de prévision avec baseline naïve de référence (honnêteté méthodologique).

⚠️ AVERTISSEMENT
   Les prix d'actions sont très proches d'une marche aléatoire à court terme.
   Ce module est un outil d'ANALYSE et d'APPRENTISSAGE, pas un conseil
   d'investissement. La prévision n'a de valeur que comparée à une baseline.

Dépendances :
    pip install yfinance pandas numpy plotly scikit-learn
    pip install xgboost   # optionnel (sinon repli sur scikit-learn)

Exemple minimal :
    from stock_analyzer import StockAnalyzer
    sa = StockAnalyzer("AAPL")
    sa.run_full_analysis(forecast_horizon=5)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# --- Imports "doux" : on dégrade proprement si une lib manque -----------------
try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None
    make_subplots = None

# Modèle ML : XGBoost si dispo, sinon GradientBoosting de scikit-learn
try:
    from xgboost import XGBRegressor
    _ML_BACKEND = "xgboost"
except ImportError:  # pragma: no cover
    from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor  # type: ignore
    _ML_BACKEND = "sklearn"

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


# =============================================================================
#  ÉTAPE 1 — Conteneur de résultats
# =============================================================================
@dataclass
class ForecastReport:
    """Résultat d'une évaluation de prévision, comparée à la baseline naïve."""
    model_name: str
    mae: float
    rmse: float
    directional_accuracy: float          # % de fois où le SIGNE du mouvement est correct
    naive_mae: float
    naive_rmse: float
    beats_naive: bool                    # le ML fait-il VRAIMENT mieux que "demain = aujourd'hui" ?
    future: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> str:
        verdict = "✅ bat la baseline" if self.beats_naive else "❌ ne bat PAS la baseline naïve"
        return (
            f"\n=== Rapport de prévision ({self.model_name}) ===\n"
            f"  MAE  modèle : {self.mae:,.4f}   |  MAE  naïf : {self.naive_mae:,.4f}\n"
            f"  RMSE modèle : {self.rmse:,.4f}   |  RMSE naïf : {self.naive_rmse:,.4f}\n"
            f"  Précision directionnelle : {self.directional_accuracy:.1%} "
            f"(50% = pile ou face)\n"
            f"  Verdict : {verdict}\n"
        )


# =============================================================================
#  CLASSE PRINCIPALE
# =============================================================================
class StockAnalyzer:
    """
    Pipeline complet pour une action.

    Paramètres
    ----------
    ticker : str
        Symbole boursier (ex. 'AAPL', 'TSLA', 'MC.PA', 'SHOP.TO').
    period : str
        Profondeur d'historique yfinance ('max', '10y', '5y', '1y'...).
    interval : str
        Granularité ('1d', '1wk', '1mo').
    """

    def __init__(self, ticker: str, period: str = "max", interval: str = "1d"):
        if yf is None:
            raise ImportError("yfinance est requis : pip install yfinance")
        self.ticker = ticker.upper()
        self.period = period
        self.interval = interval
        self._yf = yf.Ticker(self.ticker)

        self.prices: Optional[pd.DataFrame] = None
        self.revenue: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ #
    #  ÉTAPE 2 — Extraction des cours  (généralise Q1/Q3)
    # ------------------------------------------------------------------ #
    def fetch_prices(self) -> pd.DataFrame:
        """Télécharge l'historique des cours et le met en forme."""
        df = self._yf.history(period=self.period, interval=self.interval)
        if df.empty:
            raise ValueError(
                f"Aucune donnée pour '{self.ticker}'. Vérifie le symbole "
                f"(suffixe de place requis hors US : .PA, .TO, .L ...)."
            )
        df.reset_index(inplace=True)                      # Date devient une colonne (cf. projet)
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        self.prices = df
        return df

    # ------------------------------------------------------------------ #
    #  ÉTAPE 3 — Extraction des revenus  (remplace le scraping Q2/Q4)
    # ------------------------------------------------------------------ #
    def fetch_revenue(self) -> pd.DataFrame:
        """
        Récupère le chiffre d'affaires trimestriel depuis les états financiers.
        Amélioration majeure : fonctionne pour toute entreprise, sans URL figée.
        """
        fin = self._yf.quarterly_financials
        rev = pd.DataFrame(columns=["Date", "Revenue"])
        if fin is not None and "Total Revenue" in fin.index:
            serie = fin.loc["Total Revenue"].dropna()
            rev = pd.DataFrame({
                "Date": pd.to_datetime(serie.index),
                "Revenue": serie.values.astype(float),
            }).sort_values("Date").reset_index(drop=True)
        else:
            print(f"ℹ️  Revenus indisponibles via yfinance pour {self.ticker}.")
        self.revenue = rev
        return rev

    # ------------------------------------------------------------------ #
    #  ÉTAPE 4 — Indicateurs techniques  (au-delà de make_graph)
    # ------------------------------------------------------------------ #
    def add_indicators(self) -> pd.DataFrame:
        """Ajoute rendements, moyennes mobiles, volatilité et RSI."""
        if self.prices is None:
            self.fetch_prices()
        df = self.prices.copy()

        df["Return"] = df["Close"].pct_change()
        df["LogReturn"] = np.log(df["Close"]).diff()
        df["SMA_20"] = df["Close"].rolling(20).mean()
        df["SMA_50"] = df["Close"].rolling(50).mean()
        df["SMA_200"] = df["Close"].rolling(200).mean()
        df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
        df["Volatility_20"] = df["Return"].rolling(20).std() * np.sqrt(252)  # annualisée
        df["RSI_14"] = self._rsi(df["Close"], 14)

        self.prices = df
        return df

    @staticmethod
    def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
        """Relative Strength Index (0-100). >70 = suracheté, <30 = survendu."""
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(window).mean()
        loss = (-delta.clip(upper=0)).rolling(window).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    # ------------------------------------------------------------------ #
    #  ÉTAPE 5 — Dashboard interactif  (généralise Q5/Q6)
    # ------------------------------------------------------------------ #
    def plot_dashboard(self, max_date: Optional[str] = None):
        """Affiche cours + moyennes mobiles, volume, RSI et revenus."""
        if go is None:
            raise ImportError("plotly est requis : pip install plotly")
        if self.prices is None or "SMA_20" not in self.prices:
            self.add_indicators()
        if self.revenue is None:
            self.fetch_revenue()

        df = self.prices
        if max_date:
            df = df[df["Date"] <= max_date]

        fig = make_subplots(
            rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
            row_heights=[0.45, 0.15, 0.15, 0.25],
            subplot_titles=(
                f"{self.ticker} — Cours & moyennes mobiles",
                "Volume", "RSI (14)", "Chiffre d'affaires trimestriel",
            ),
        )
        # Cours + MM
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Clôture",
                                 line=dict(width=1)), row=1, col=1)
        for col, color in [("SMA_50", "orange"), ("SMA_200", "crimson")]:
            fig.add_trace(go.Scatter(x=df["Date"], y=df[col], name=col,
                                     line=dict(width=1, color=color)), row=1, col=1)
        # Volume
        fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], name="Volume",
                             marker=dict(opacity=0.5)), row=2, col=1)
        # RSI
        fig.add_trace(go.Scatter(x=df["Date"], y=df["RSI_14"], name="RSI",
                                 line=dict(color="purple", width=1)), row=3, col=1)
        fig.add_hline(y=70, line=dict(dash="dot", color="red"), row=3, col=1)
        fig.add_hline(y=30, line=dict(dash="dot", color="green"), row=3, col=1)
        # Revenus
        if self.revenue is not None and not self.revenue.empty:
            fig.add_trace(go.Bar(x=self.revenue["Date"], y=self.revenue["Revenue"],
                                 name="CA", marker=dict(color="seagreen")), row=4, col=1)

        fig.update_layout(height=1000, showlegend=True,
                          title=f"Tableau de bord — {self.ticker}",
                          xaxis4_rangeslider_visible=False)
        fig.show()
        return fig

    # ------------------------------------------------------------------ #
    #  ÉTAPE 6 — Construction des variables pour le ML
    # ------------------------------------------------------------------ #
    def build_features(self, n_lags: int = 5) -> pd.DataFrame:
        """
        Crée des variables explicatives à partir du PASSÉ uniquement
        (aucune fuite de données future). Cible = rendement log du jour suivant.
        """
        if self.prices is None or "LogReturn" not in self.prices:
            self.add_indicators()
        df = self.prices.copy()

        feats = pd.DataFrame(index=df.index)
        for lag in range(1, n_lags + 1):
            feats[f"ret_lag{lag}"] = df["LogReturn"].shift(lag)
        feats["vol_20"] = df["Volatility_20"].shift(1)
        feats["rsi_14"] = df["RSI_14"].shift(1)
        feats["sma_ratio"] = (df["Close"] / df["SMA_50"]).shift(1)
        feats["dow"] = df["Date"].dt.dayofweek
        feats["month"] = df["Date"].dt.month

        feats["target"] = df["LogReturn"].shift(-1)   # ce qu'on cherche à prédire
        feats["Date"] = df["Date"]
        feats["Close"] = df["Close"]
        return feats.dropna().reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  ÉTAPE 7 — Prévision + comparaison à la baseline naïve
    # ------------------------------------------------------------------ #
    def forecast(self, n_lags: int = 5, horizon: int = 5,
                 n_splits: int = 5) -> ForecastReport:
        """
        Entraîne un modèle, l'évalue en validation temporelle, le compare
        TOUJOURS à la baseline naïve, puis projette `horizon` jours.
        """
        data = self.build_features(n_lags=n_lags)
        feature_cols = [c for c in data.columns
                        if c not in ("target", "Date", "Close")]
        X, y = data[feature_cols].values, data["target"].values

        # --- Validation temporelle (pas de mélange aléatoire !) -------------
        tscv = TimeSeriesSplit(n_splits=n_splits)
        preds, trues, naive = [], [], []
        for tr, te in tscv.split(X):
            model = self._new_model()
            model.fit(X[tr], y[tr])
            preds.extend(model.predict(X[te]))
            trues.extend(y[te])
            # baseline naïve : "le rendement de demain = celui d'aujourd'hui"
            naive.extend(data["ret_lag1"].values[te])

        preds, trues, naive = map(np.array, (preds, trues, naive))
        mae = mean_absolute_error(trues, preds)
        rmse = np.sqrt(mean_squared_error(trues, preds))
        n_mae = mean_absolute_error(trues, naive)
        n_rmse = np.sqrt(mean_squared_error(trues, naive))
        dir_acc = float(np.mean(np.sign(preds) == np.sign(trues)))

        # --- Projection future (itérative — incertitude croissante) ---------
        future = self._project_future(data, feature_cols, n_lags, horizon)

        return ForecastReport(
            model_name=f"{_ML_BACKEND} (lags={n_lags})",
            mae=mae, rmse=rmse, directional_accuracy=dir_acc,
            naive_mae=n_mae, naive_rmse=n_rmse,
            beats_naive=(rmse < n_rmse),
            future=future,
        )

    def _new_model(self):
        """Instancie le modèle ML selon le backend disponible."""
        if _ML_BACKEND == "xgboost":
            return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                subsample=0.8, colsample_bytree=0.8, random_state=42)
        return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                            subsample=0.8, random_state=42)

    def _project_future(self, data, feature_cols, n_lags, horizon) -> pd.DataFrame:
        """Prévision multi-pas. ⚠️ Fiabilité décroissante avec l'horizon."""
        model = self._new_model()
        model.fit(data[feature_cols].values, data["target"].values)

        recent_rets = list(data["ret_lag1"].values[-n_lags:])
        last_close = float(data["Close"].iloc[-1])
        last_date = pd.to_datetime(data["Date"].iloc[-1])
        last_row = data[feature_cols].iloc[-1].copy()

        rows = []
        price = last_close
        for h in range(1, horizon + 1):
            for lag in range(1, n_lags + 1):
                last_row[f"ret_lag{lag}"] = recent_rets[-lag]
            pred_ret = float(model.predict(last_row.values.reshape(1, -1))[0])
            price *= np.exp(pred_ret)
            future_date = last_date + pd.tseries.offsets.BDay(h)
            rows.append({"Date": future_date, "PredReturn": pred_ret,
                         "PredClose": price})
            recent_rets.append(pred_ret)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    #  Orchestrateur tout-en-un
    # ------------------------------------------------------------------ #
    def run_full_analysis(self, forecast_horizon: int = 5, show_plot: bool = True):
        """Exécute le pipeline complet et imprime un récapitulatif."""
        print(f"▶  Analyse de {self.ticker}")
        self.fetch_prices()
        self.fetch_revenue()
        self.add_indicators()
        print(f"   {len(self.prices)} séances chargées "
              f"({self.prices['Date'].min().date()} → {self.prices['Date'].max().date()})")
        if show_plot:
            self.plot_dashboard()
        report = self.forecast(horizon=forecast_horizon)
        print(report.summary())
        print("Projection (à interpréter avec une grande prudence) :")
        print(report.future.to_string(index=False))
        return report


# =============================================================================
#  Démo
# =============================================================================
if __name__ == "__main__":
    import sys
    symbol = sys.argv[1] if len(sys.argv) > 1 else "TSLA"
    analyzer = StockAnalyzer(symbol)
    analyzer.run_full_analysis(forecast_horizon=5)
