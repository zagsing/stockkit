"""
stockkit — Boîte à outils d'analyse et de gestion du risque d'actions
=====================================================================

Un projet unifié pour : extraire, visualiser, prévoir la volatilité (HAR /
EWMA / GARCH) et dimensionner une position — sur n'importe quel ticker.

Inspiré du projet IBM "Python Project for Data Science", puis industrialisé.

Usage rapide
------------
    from stockkit import StockPipeline
    StockPipeline("AAPL").run(equity=25_000)

Ou composant par composant :
    from stockkit import StockAnalyzer, VolatilityForecaster, GarchForecaster, PositionSizer

⚠️ Outil d'analyse et d'apprentissage, pas un conseil en investissement.
"""

from .analyzer import StockAnalyzer
from .volatility import VolatilityForecaster
from .garch import GarchForecaster
from .sizing import PositionSizer
from .backtest import Backtester, BacktestResult
from .pipeline import StockPipeline, PipelineResult

__version__ = "1.1.0"
__all__ = [
    "StockAnalyzer",
    "VolatilityForecaster",
    "GarchForecaster",
    "PositionSizer",
    "Backtester",
    "BacktestResult",
    "StockPipeline",
    "PipelineResult",
]
