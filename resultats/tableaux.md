## Comparaison des modèles

| Modèle | RMSE CV (DT) | ± écart-type | R² apprentissage | R² test | MAE test (DT) | RMSE test (DT) | Hyperparamètres |
|---|---|---|---|---|---|---|---|
| Régression linéaire | 220685 | 24638 | 0.652 | 0.589 | 99966 | 187259 | — |
| Régression polynomiale (deg. 2) | 219253 | 26940 | 0.661 | 0.599 | 99556 | 185063 | {"alpha": 0.1} |
| KNN | 241657 | 20205 | 0.996 | 0.557 | 103839 | 194426 | {"n_neighbors": 5, "weights": "distance"} |
| Arbre de décision | 244027 | 15900 | 0.654 | 0.473 | 107535 | 212124 | {"max_depth": 6, "min_samples_leaf": 5} |
| Forêt aléatoire | 217741 | 17245 | 0.934 | 0.579 | 96928 | 189687 | {"max_features": 1.0, "min_samples_leaf": 1} |

## Métriques du modèle retenu

| Métrique | Apprentissage | Test |
|---|---|---|
| MAE (DT) | 107 024 | 99 966 |
| MSE (DT²) | 47 768 760 781 | 35 065 997 702 |
| RMSE (DT) | 218 561 | 187 259 |
| R² | 0.652 | 0.589 |
| R² (échelle log) | 0.703 | 0.665 |
| Erreur relative médiane | 23.8% | 24.2% |
