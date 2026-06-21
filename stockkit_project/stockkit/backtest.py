"""
backtest.py — Backtest honnête d'une stratégie de dimensionnement par la volatilité.

Question posée : la stratégie de "vol targeting" (réduire l'exposition quand la
vol prévue monte) aurait-elle créé de la valeur dans le passé, FRAIS INCLUS,
par rapport à un simple buy & hold ?

Méthode (sans tricher) :
  - La vol est estimée uniquement à partir du PASSÉ (décalage d'un jour) : aucune
    information future n'entre dans la décision → pas de look-ahead bias.
  - Le poids visé = vol_cible / vol_prévue, plafonné au levier max.
  - Rééquilibrage tous les `rebalance` jours ; des frais sont prélevés à chaque
    changement de position (proportionnels au turnover).
  - On compare à un buy & hold (100% investi en permanence).

⚠️ Limites d'un backtest : la performance passée ne préjuge pas du futur, un
   backtest est sensible au surapprentissage, et la réalité ajoute slippage,
   liquidité et fiscalité. Outil d'analyse, pas un conseil d'investissement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class StrategyStats:
    """Mesures de performance d'une stratégie."""
    name: str
    cagr: float            # rendement annualisé composé
    ann_vol: float         # volatilité annualisée réalisée
    sharpe: float          # rendement ajusté du risque
    max_drawdown: float    # pire perte depuis un sommet (négatif)
    calmar: float          # cagr / |max drawdown|
    avg_exposure: float    # exposition moyenne (1.0 = 100% investi)
    annual_turnover: float # rotation annuelle du portefeuille
    final_equity: float    # 1$ investi devient...

    def row(self) -> dict:
        return {
            "Stratégie": self.name,
            "CAGR": f"{self.cagr:.1%}",
            "Vol": f"{self.ann_vol:.1%}",
            "Sharpe": f"{self.sharpe:.2f}",
            "Max DD": f"{self.max_drawdown:.1%}",
            "Calmar": f"{self.calmar:.2f}",
            "Expo moy.": f"{self.avg_exposure:.0%}",
            "Turnover/an": f"{self.annual_turnover:.1f}x",
            "1$ →": f"{self.final_equity:.2f}$",
        }


@dataclass
class BacktestResult:
    stats: pd.DataFrame
    equity: pd.DataFrame          # courbes de capital (index = dates)
    verdict: str

    def summary(self) -> str:
        return ("\n=== Backtest : Vol targeting vs Buy & Hold ===\n"
                + self.stats.to_string(index=False)
                + f"\n\n  {self.verdict}\n"
                + "  ⚠️ Performance passée non garante du futur. Analyse, "
                  "pas un conseil d'investissement.")


class Backtester:
    """
    Backtest d'une stratégie vol-targeting contre un buy & hold.

    Paramètres
    ----------
    prices : DataFrame ['Date','Close']
    target_vol : float       Vol annualisée cible (défaut 0.15).
    max_leverage : float     Exposition maximale (défaut 1.0 = pas de levier).
    vol_window : int         Fenêtre d'estimation de la vol (jours, défaut 20).
    rebalance : int          Fréquence de rééquilibrage en jours (défaut 5).
    cost_bps : float         Frais par transaction en points de base (défaut 5 = 0,05%).
    rf : float               Taux sans risque annualisé pour la part en cash (défaut 0).
    """

    def __init__(self, prices: pd.DataFrame, target_vol: float = 0.15,
                 max_leverage: float = 1.0, vol_window: int = 20,
                 rebalance: int = 5, cost_bps: float = 5.0, rf: float = 0.0):
        df = prices[["Date", "Close"]].copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        df["ret"] = df["Close"].pct_change()
        self.df = df
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.vol_window = vol_window
        self.rebalance = rebalance
        self.cost = cost_bps / 1e4
        self.rf_daily = rf / TRADING_DAYS

    # ------------------------------------------------------------------ #
    def _weights(self) -> pd.Series:
        """Poids visé par vol targeting, calculé sur le PASSÉ uniquement."""
        # vol estimée à t-1 (shift(1) = aucune info future)
        fcast_vol = (self.df["ret"].rolling(self.vol_window).std()
                     * np.sqrt(TRADING_DAYS)).shift(1)
        desired = (self.target_vol / fcast_vol).clip(upper=self.max_leverage)

        # rééquilibrage périodique : on ne met à jour le poids effectif
        # que tous les `rebalance` jours, on le maintient entre deux.
        w = pd.Series(np.nan, index=self.df.index)
        last = 0.0
        for i in range(len(self.df)):
            if i % self.rebalance == 0 and not np.isnan(desired.iloc[i]):
                last = float(desired.iloc[i])
            w.iloc[i] = last
        return w.fillna(0.0)

    # ------------------------------------------------------------------ #
    def _stats(self, strat_ret: pd.Series, weights: pd.Series,
               name: str) -> StrategyStats:
        strat_ret = strat_ret.dropna()
        equity = (1 + strat_ret).cumprod()
        n = len(strat_ret)
        cagr = equity.iloc[-1] ** (TRADING_DAYS / n) - 1 if n else 0.0
        ann_vol = strat_ret.std() * np.sqrt(TRADING_DAYS)
        sharpe = ((strat_ret.mean() - self.rf_daily) / strat_ret.std()
                  * np.sqrt(TRADING_DAYS)) if strat_ret.std() > 0 else 0.0
        roll_max = equity.cummax()
        max_dd = (equity / roll_max - 1).min()
        calmar = cagr / abs(max_dd) if max_dd < 0 else float("nan")
        turnover = weights.diff().abs().sum() / n * TRADING_DAYS
        return StrategyStats(
            name=name, cagr=cagr, ann_vol=ann_vol, sharpe=sharpe,
            max_drawdown=max_dd, calmar=calmar,
            avg_exposure=weights.reindex(strat_ret.index).mean(),
            annual_turnover=turnover, final_equity=equity.iloc[-1])

    # ------------------------------------------------------------------ #
    def run(self) -> BacktestResult:
        df = self.df
        w = self._weights()

        # Rendement stratégie = expo×rendement actif + cash − frais sur turnover
        turnover_daily = w.diff().abs().fillna(w.abs())
        cost_daily = turnover_daily * self.cost
        strat_ret = (w * df["ret"]
                     + (1 - w) * self.rf_daily
                     - cost_daily)

        # Benchmark buy & hold (100% investi en permanence)
        bh_w = pd.Series(1.0, index=df.index)
        bh_ret = df["ret"].copy()

        # On aligne les deux sur la même période valide
        valid = strat_ret.notna() & bh_ret.notna()
        strat_ret, bh_ret = strat_ret[valid], bh_ret[valid]
        w_v, bh_w_v = w[valid], bh_w[valid]

        s_strat = self._stats(strat_ret, w_v, "Vol targeting")
        s_bh = self._stats(bh_ret, bh_w_v, "Buy & Hold")

        equity = pd.DataFrame({
            "Date": df["Date"][valid].values,
            "Vol targeting": (1 + strat_ret).cumprod().values,
            "Buy & Hold": (1 + bh_ret).cumprod().values,
        })

        stats = pd.DataFrame([s_strat.row(), s_bh.row()])
        verdict = self._verdict(s_strat, s_bh)
        return BacktestResult(stats=stats, equity=equity, verdict=verdict)

    @staticmethod
    def _verdict(strat: StrategyStats, bh: StrategyStats) -> str:
        better_sharpe = strat.sharpe > bh.sharpe
        better_dd = strat.max_drawdown > bh.max_drawdown  # moins négatif = mieux
        if better_sharpe and better_dd:
            return ("Verdict : le vol targeting améliore le rendement ajusté du "
                    "risque ET réduit la perte maximale. Sa valeur est dans le "
                    "CONTRÔLE DU RISQUE, pas forcément le rendement brut.")
        if better_dd and not better_sharpe:
            return ("Verdict : le vol targeting réduit la perte maximale mais "
                    "n'améliore pas le Sharpe. Il lisse le risque au prix d'un "
                    "peu de rendement — utile si tu privilégies la stabilité.")
        if better_sharpe and not better_dd:
            return ("Verdict : meilleur Sharpe mais drawdown comparable ou pire. "
                    "À examiner selon ta tolérance aux pertes.")
        return ("Verdict : sur cet actif, le buy & hold domine. Le vol targeting "
                "brille surtout sur les actifs très volatils ou en marché agité ; "
                "sur une tendance haussière calme, rester investi paie.")

    # ------------------------------------------------------------------ #
    def plot(self, result: BacktestResult):
        try:
            import plotly.graph_objects as go
        except ImportError:
            raise ImportError("plotly requis : pip install plotly")
        e = result.equity
        fig = go.Figure()
        for col, color in [("Vol targeting", "crimson"), ("Buy & Hold", "steelblue")]:
            fig.add_trace(go.Scatter(x=e["Date"], y=e[col], name=col,
                                     line=dict(width=1.5, color=color)))
        fig.update_layout(
            title="Backtest — capital de 1$ investi",
            yaxis_title="Capital (×)", yaxis_type="log", height=520)
        fig.show()
        return fig
