"""
position_sizer.py
=================

Traduit une PRÉVISION DE VOLATILITÉ en TAILLE DE POSITION concrète.

Principe central : la volatilité prévue dicte l'exposition.
  Plus le risque attendu est élevé, plus la position doit être petite, pour
  garder un risque de portefeuille à peu près CONSTANT dans le temps. C'est la
  logique inverse de l'intuition naïve ("j'achète toujours pour 10 000 $").

Trois méthodes complémentaires sont fournies :
  1. Volatility targeting : viser une vol de portefeuille cible (ex. 15%/an).
  2. Risque fixe par trade : ne jamais risquer plus de X% du capital sur un stop.
  3. Kelly fractionnel : taille optimale théorique, fortement bridée (l'edge
     réel est presque toujours surestimé → on n'utilise qu'une fraction).

⚠️ AVERTISSEMENT IMPORTANT
   Ceci est un outil pédagogique d'aide au calcul, PAS un conseil en
   investissement. Je ne suis pas conseiller financier. Le dimensionnement
   gère le risque, il ne garantit aucun gain. Les pertes peuvent dépasser les
   estimations (gaps, illiquidité, événements extrêmes). Adapte toujours à ta
   situation, ta fiscalité (Québec : CELI/REER...) et ta tolérance au risque,
   idéalement avec un professionnel.

Dépendances : pandas, numpy (yfinance/arch seulement si on enchaîne les modules)

Exemple :
    from position_sizer import PositionSizer
    ps = PositionSizer(equity=25_000, price=240.0, forecast_vol=0.45)
    ps.report()
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class SizingResult:
    method: str
    weight: float          # fraction du capital allouée (1.0 = 100%)
    position_value: float  # montant en $
    shares: float          # nombre d'actions
    note: str

    def as_row(self) -> dict:
        return {"Méthode": self.method, "Poids": f"{self.weight:.0%}",
                "Montant $": f"{self.position_value:,.0f}",
                "Actions": f"{self.shares:,.1f}", "Commentaire": self.note}


class PositionSizer:
    """
    Calcule des tailles de position à partir de la volatilité prévue.

    Paramètres
    ----------
    equity : float          Capital total disponible ($).
    price : float           Prix actuel de l'action ($).
    forecast_vol : float    Volatilité ANNUALISÉE prévue (décimal, ex. 0.45).
                            Vient idéalement de GarchForecaster / VolatilityForecaster.
    target_vol : float      Vol annualisée cible du portefeuille (défaut 0.15).
    max_leverage : float    Effet de levier maximal autorisé (défaut 1.0 = pas de levier).
    risk_per_trade : float  Fraction du capital risquée sur un trade (défaut 0.01 = 1%).
    stop_in_daily_vol : float  Distance du stop, en nombre d'écarts-types quotidiens (défaut 2).
    """

    def __init__(self, equity: float, price: float, forecast_vol: float,
                 target_vol: float = 0.15, max_leverage: float = 1.0,
                 risk_per_trade: float = 0.01, stop_in_daily_vol: float = 2.0):
        if forecast_vol <= 0 or price <= 0 or equity <= 0:
            raise ValueError("equity, price et forecast_vol doivent être positifs.")
        self.equity = equity
        self.price = price
        self.vol = forecast_vol
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.risk_per_trade = risk_per_trade
        self.stop_in_daily_vol = stop_in_daily_vol
        self.daily_vol = forecast_vol / np.sqrt(TRADING_DAYS)

    # ------------------------------------------------------------------ #
    #  Méthode 1 — Volatility targeting
    # ------------------------------------------------------------------ #
    def vol_target(self) -> SizingResult:
        """Poids = vol cible / vol prévue, plafonné au levier max."""
        weight = min(self.target_vol / self.vol, self.max_leverage)
        value = weight * self.equity
        return SizingResult(
            "Vol targeting", weight, value, value / self.price,
            note=f"vise {self.target_vol:.0%}/an ; vol prévue {self.vol:.0%}",
        )

    # ------------------------------------------------------------------ #
    #  Méthode 2 — Risque fixe par trade (stop basé sur la vol)
    # ------------------------------------------------------------------ #
    def fixed_risk(self) -> SizingResult:
        """Taille telle qu'un stop à k·σ_quotidien ne perde que risk_per_trade·capital."""
        stop_distance = self.stop_in_daily_vol * self.daily_vol * self.price  # en $/action
        risk_amount = self.risk_per_trade * self.equity
        shares = risk_amount / stop_distance
        value = min(shares * self.price, self.max_leverage * self.equity)
        shares = value / self.price
        weight = value / self.equity
        stop_price = self.price - stop_distance
        return SizingResult(
            "Risque fixe", weight, value, shares,
            note=(f"risque {self.risk_per_trade:.0%} du capital ; "
                  f"stop ≈ {stop_price:,.2f}$ (−{stop_distance/self.price:.1%})"),
        )

    # ------------------------------------------------------------------ #
    #  Méthode 3 — Kelly fractionnel
    # ------------------------------------------------------------------ #
    def kelly(self, expected_annual_return: float, fraction: float = 0.25) -> SizingResult:
        """
        f* = rendement attendu / variance. On n'applique qu'une FRACTION (défaut 1/4)
        car l'edge réel est presque toujours surestimé → Kelly plein ruine souvent.
        """
        f_full = expected_annual_return / (self.vol ** 2)
        weight = float(np.clip(f_full * fraction, 0, self.max_leverage))
        value = weight * self.equity
        return SizingResult(
            f"Kelly {fraction:.0%}", weight, value, value / self.price,
            note=(f"hypothèse rendement {expected_annual_return:.0%}/an "
                  f"(Kelly plein = {min(f_full,9):.0%}, jugé trop agressif)"),
        )

    # ------------------------------------------------------------------ #
    #  Rapport comparatif
    # ------------------------------------------------------------------ #
    def report(self, expected_annual_return: float | None = None) -> pd.DataFrame:
        results = [self.vol_target(), self.fixed_risk()]
        if expected_annual_return is not None:
            results.append(self.kelly(expected_annual_return))

        df = pd.DataFrame([r.as_row() for r in results])
        print(f"\n=== Dimensionnement — capital {self.equity:,.0f}$, "
              f"prix {self.price:,.2f}$, vol prévue {self.vol:.0%}/an ===")
        print(df.to_string(index=False))
        print(f"\n  Repère : vol quotidienne ≈ {self.daily_vol:.1%} "
              f"→ une position de {self.equity:,.0f}$ bougerait de "
              f"±{self.daily_vol*self.equity:,.0f}$ par jour en moyenne.")
        print("  ⚠️ Aide au calcul, pas un conseil d'investissement.")
        return df

    # ------------------------------------------------------------------ #
    #  Intégration directe avec un GarchForecast
    # ------------------------------------------------------------------ #
    @classmethod
    def from_garch(cls, garch_forecast, equity: float, price: float,
                   conservative: bool = True, **kwargs) -> "PositionSizer":
        """
        Construit le sizer depuis un résultat GarchForecaster.
        conservative=True utilise la BORNE HAUTE de l'IC (sizing prudent :
        on se prépare au pire scénario de vol plausible).
        """
        s = garch_forecast.annualized_summary
        vol = s["high"] if conservative else s["median"]
        return cls(equity=equity, price=price, forecast_vol=vol, **kwargs)


if __name__ == "__main__":
    # Démo : 25 000$, action à 240$, vol prévue 45%/an (typique d'une action agitée)
    ps = PositionSizer(equity=25_000, price=240.0, forecast_vol=0.45,
                       target_vol=0.15, risk_per_trade=0.01)
    ps.report(expected_annual_return=0.12)

    print("\n--- Effet d'une vol plus basse (action calme, 18%/an) ---")
    PositionSizer(equity=25_000, price=240.0, forecast_vol=0.18,
                  target_vol=0.15).report()
