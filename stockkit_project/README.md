# 📊 stockkit

Boîte à outils Python pour **analyser, visualiser, prévoir le risque et dimensionner une position** sur n'importe quelle action.

Le projet part du devoir final IBM *Python Project for Data Science* (extraction Tesla/GameStop) et l'industrialise : un seul ticker à changer, des données fondamentales robustes, un dashboard enrichi, et surtout une couche de **prévision de volatilité** et de **gestion du risque** absente du cours original.

> ⚠️ Outil d'analyse et d'apprentissage. **Ce n'est pas un conseil en investissement.** La gestion du risque ne garantit aucun gain ; les pertes peuvent dépasser les estimations (gaps, événements extrêmes). Adapte à ta situation et ta fiscalité.

## Installation

```bash
pip install -r requirements.txt
```

`xgboost` est optionnel : en son absence, le code se replie automatiquement sur scikit-learn.

## Démarrage rapide

```python
from stockkit import StockPipeline

# Pipeline complet en une ligne
StockPipeline("AAPL").run(equity=25_000)
```

Ou composant par composant :

```python
from stockkit import StockAnalyzer, VolatilityForecaster, GarchForecaster, PositionSizer
```

## Architecture

```
stockkit_project/
├── requirements.txt
├── example.py              ← démos prêtes à lancer
├── README.md
└── stockkit/
    ├── __init__.py         ← API publique
    ├── analyzer.py         ← StockAnalyzer : extraction, indicateurs, dashboard
    ├── volatility.py       ← VolatilityForecaster : HAR / EWMA / ML comparés
    ├── garch.py            ← GarchForecaster : GARCH/EGARCH + intervalles de confiance
    ├── sizing.py           ← PositionSizer : vol targeting / risque fixe / Kelly
    ├── backtest.py         ← Backtester : vol targeting vs buy & hold, frais inclus
    └── pipeline.py         ← StockPipeline : orchestre tout, charge les données 1 fois
```

## Les cinq briques

| Module | Rôle | Idée clé |
|---|---|---|
| `StockAnalyzer` | Cours + revenus + indicateurs + dashboard Plotly | Moyennes mobiles, RSI, volatilité, volume |
| `VolatilityForecaster` | Prévoit la volatilité réalisée | Compare le ML à 3 baselines (persistance, EWMA, HAR) |
| `GarchForecaster` | GARCH/EGARCH | Fournit des **intervalles de confiance** sur la vol |
| `PositionSizer` | Taille de position | Plus la vol prévue est haute, plus la position est petite |
| `Backtester` | Test historique | Mesure la valeur réelle de la stratégie, **frais inclus** |

## Philosophie : l'honnêteté avant la performance

- **Direction du prix** : quasi imprévisible (proche d'une marche aléatoire). Le module de base le montre en comparant à une baseline naïve.
- **Volatilité** : réellement prévisible (*volatility clustering*). Mais les baselines (HAR, EWMA) sont fortes — le projet vérifie si le ML apporte un vrai gain, sans le maquiller.
- **Dimensionnement** : ne prédit pas les gains, il **stabilise le risque**.

## Exemple de sortie

```
=== Prévision de volatilité — classement des modèles ===
                 MAE    RMSE   QLIKE    corr
HAR           0.0392  0.0506  0.2274  0.2761   ← gagnant
EWMA          0.0402  0.0516  0.2366  0.3963
ML            0.0446  0.0576  0.2943  0.1179
Persistance   0.0566  0.0750  1.1704  0.2322
→ Le ML bat HAR : ❌ non (HAR suffit)

=== GARCH (t) — horizon 10 j ===
  Vol annualisée prévue : 14.3%  [IC90% : 13.6% – 16.3%]
```

## Pistes d'extension

- **Données exogènes** : taux, indices sectoriels, sentiment d'actualités (NLP).
- **EGARCH / GJR-GARCH** pour mieux capter l'effet de levier.
- **Multi-actifs** : backtest d'un portefeuille avec corrélations.

---

*Projet personnel — généralisation du devoir IBM Data Science (Coursera).*
