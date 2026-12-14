# Mini-projet Machine Learning — Estimation du prix de l'immobilier en Tunisie

ISI du Kef — L3 — Machine Learning (Mme Raouia Bouabdallah) — 2025-2026

Prédiction du prix des appartements et maisons mis en vente en Tunisie, à partir de leur surface, du nombre de pièces et de salles de bain, et de leur emplacement (gouvernorat et ville). Le projet couvre toute la chaîne : analyse exploratoire, modèle scikit-learn, API Flask et application web.

**Données :** Kaggle « Property Prices in Tunisia », 12 748 annonces publiées sur tayara.tn. Après nettoyage, il reste 3 405 annonces de vente d'appartements et de maisons.

## Structure

```
projet-ml-immobilier-tunisie/
├── data/Property_Prices_in_Tunisia.csv   jeu de données Kaggle
├── src/
│   ├── config.py                         chemins, règles de nettoyage, variables, validation
│   ├── preparation.py                    chargement et nettoyage (partagé)
│   ├── 01_analyse_exploratoire.py        étape 1 : description, nettoyage, graphiques
│   └── 02_entrainement_evaluation.py     étapes 2-3 : comparaison, choix, évaluation, sauvegarde
├── model/                                modèle entraîné (.joblib) + metadata.json
├── api/app.py                            étape 4 : API Flask
├── web/                                  étape 5 : application web (HTML / CSS / JS)
├── tests/                                tests pytest, script curl, collection Postman
├── docs/documentation_api.md             documentation technique de l'API
├── figures/                              graphiques générés (fig01 → fig14)
└── resultats/                            tableaux et textes d'interprétation générés
```

## Installation et exécution

```bash
pip install -r requirements.txt
python src/01_analyse_exploratoire.py      # figures fig01-fig09 + resultats/analyse_exploratoire.txt
python src/02_entrainement_evaluation.py   # figures fig10-fig14, métriques, modèle sauvegardé
python api/app.py                           # API + application web
```

Ouvrir ensuite **http://127.0.0.1:5000/**.

Le modèle fourni dans `model/` a été entraîné avec scikit-learn 1.9. Si l'API signale une erreur au chargement du modèle (version différente de scikit-learn), relancez simplement `python src/02_entrainement_evaluation.py` pour le régénérer.

Pour tester l'API, trois possibilités :
- `python -m pytest tests/ -v` ;
- `bash tests/test_api_curl.sh` ;
- importer la collection Postman `tests/postman_collection.json`.

## Résultats principaux

- 5 modèles comparés par validation croisée à 5 plis : régression linéaire, régression polynomiale, KNN, arbre de décision et forêt aléatoire.
- Modèle retenu : **régression linéaire** sur log(prix), avec log(surface). Ses performances sont aussi bonnes que celles de la forêt aléatoire (écart plus petit que la variabilité entre plis), et elle est bien plus simple à interpréter.
- Résultats sur le test : **R² = 0,59** (0,67 en échelle log), MAE ≈ 100 000 DT, erreur relative médiane de 24 %.
- Ce que montre le modèle :
  - doubler la surface augmente le prix d'environ 68 % ;
  - une salle de bain supplémentaire ajoute environ 18 % ;
  - un même appartement de 100 m² vaut environ 72 000 DT au Kef et 211 000 DT à Tunis.
