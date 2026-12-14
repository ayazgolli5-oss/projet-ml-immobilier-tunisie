# Documentation technique de l'API d'estimation immobilière

API REST développée avec **Flask**. Au démarrage, elle charge le modèle entraîné (`model/modele_prix_immobilier.joblib`). Elle renvoie ensuite le prix estimé d'un appartement ou d'une maison à vendre en Tunisie, en dinars (DT).

## Lancement

```bash
python api/app.py
```

- API : `http://127.0.0.1:5000`
- L'application web est servie à la même adresse : `http://127.0.0.1:5000/`
- CORS activé : l'API répond aussi à une page ouverte depuis le disque (`web/index.html`).

## Fonctionnement interne

1. Au démarrage, l'API charge le pipeline scikit-learn (joblib) et `model/metadata.json` : gouvernorats et villes connus, plages de valeurs, métriques.
2. Chaque requête `POST /api/predict` est **validée** :
   - champs obligatoires, types et bornes ;
   - type de bien connu ;
   - gouvernorat connu ;
   - ville appartenant bien à ce gouvernorat.
3. Les données valides sont mises dans un `DataFrame`, puis passées au pipeline. Le pipeline refait exactement la préparation de l'entraînement : log de la surface, standardisation, encodage one-hot du type, du gouvernorat et de la ville. Il applique ensuite la régression.
4. Le modèle prédit `log(prix)`. La valeur est reconvertie automatiquement en dinars (`exp`).
5. La réponse ajoute :
   - le prix au m² ;
   - une comparaison avec le prix médian du gouvernorat ;
   - une fourchette indicative ;
   - des avertissements si l'estimation est peu fiable.

## Routes

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | Vérifier que l'API tourne et que le modèle est chargé |
| GET | `/api/model-info` | Modèle, métriques, variables, gouvernorats avec leurs villes et leur prix médian au m² |
| POST | `/api/predict` | Estimer un bien (objet JSON) ou plusieurs (liste JSON) |

### `GET /api/health`

```json
{ "statut": "ok", "modele_charge": true, "modele": "Régression linéaire" }
```

### `GET /api/model-info`

Renvoie :
- le nom du modèle, sa date d'entraînement et ses métriques de test ;
- les bornes des variables numériques ;
- les types de bien acceptés ;
- pour chaque gouvernorat : nombre d'annonces, prix médian au m² et liste des villes acceptées.

L'application web s'en sert pour remplir les listes déroulantes.

### `POST /api/predict`

En-tête obligatoire : `Content-Type: application/json`

#### Format d'entrée : 6 champs obligatoires

| Champ | Type | Valeurs acceptées | Signification |
|---|---|---|---|
| `category` | texte | `"Appartements"` ou `"Maisons et Villas"` | Type de bien |
| `size` | nombre | 30 à 1 500 | Surface en m² |
| `room_count` | entier | 1 à 10 | Nombre de pièces (un S+2 = 3 pièces) |
| `bathroom_count` | entier | 1 à 8 | Nombre de salles de bain |
| `city` | texte | un des 23 gouvernorats (ex. `"Nabeul"`, `"Tunis"`, `"Le kef"`) | Gouvernorat |
| `region` | texte | une ville de ce gouvernorat, ou `"Autres villes"` | Ville ou quartier |

- Les nombres peuvent être envoyés en texte (`"110"`).
- Les champs supplémentaires sont ignorés.
- Pour plusieurs biens, envoyer une **liste** d'objets (1 000 au plus).

```json
{
  "category": "Appartements", "size": 110, "room_count": 3, "bathroom_count": 1,
  "city": "Nabeul", "region": "Hammamet"
}
```

#### Format de sortie (succès : `200`)

```json
{
  "modele": "Régression linéaire",
  "prix_predit": 170445.2,
  "devise": "TND",
  "prix_formate": "170 445 DT",
  "prix_m2_predit": 1550,
  "prix_m2_median_gouvernorat": 1420,
  "comparaison_gouvernorat": "+9% par rapport au prix médian au m² des annonces de Nabeul",
  "intervalle_indicatif": {
    "bas": 111956.88,
    "haut": 259488.87,
    "explication": "prix × exp(± RMSE log du test) : environ 2 annonces sur 3 tombent dans cet intervalle"
  },
  "avertissements": [],
  "entree": { "category": "Appartements", "size": 110.0, "...": "..." }
}
```

| Champ | Description |
|---|---|
| `prix_predit` | Prix estimé en dinars |
| `prix_m2_predit` | Prix estimé divisé par la surface |
| `prix_m2_median_gouvernorat` | Prix médian au m² des annonces du gouvernorat, pour comparaison |
| `intervalle_indicatif` | Fourchette tirée de l'erreur du modèle sur le jeu de test (environ ×0,66 à ×1,52) |
| `avertissements` | Liste non vide si l'estimation est moins fiable (voir ci-dessous) |
| `entree` | Données utilisées, après conversion des types |

Un avertissement apparaît dans trois cas :
- le gouvernorat a moins de 20 annonces d'apprentissage ;
- une valeur sort de la plage des données ;
- le bien a moins de 10 m² par pièce.

Pour une liste en entrée, la réponse est `{"modele": ..., "nombre": n, "predictions": [...]}`.

#### Erreurs

| Code | Cas | Exemple |
|---|---|---|
| 400 | JSON absent ou mal formé | `{"erreur": "Corps JSON invalide ou absent ..."}` |
| 400 | Données invalides | `{"erreur": "Données d'entrée invalides.", "details": {"entree": ["size : doit être entre 30 et 1500 (reçu : 5)", ...]}}` |
| 404 | Route inconnue | `{"erreur": "Route introuvable. ..."}` |
| 405 | Mauvaise méthode | `{"erreur": "Méthode HTTP non autorisée pour cette route."}` |

Toutes les erreurs d'une requête sont renvoyées en une seule fois. Pour une liste, la clé de chaque bien est `bien_0`, `bien_1`, etc.

## Tests

| Outil | Utilisation |
|---|---|
| pytest | `python -m pytest tests/ -v` : 17 tests automatiques, serveur non nécessaire |
| curl | `bash tests/test_api_curl.sh` (API lancée) |
| Postman | importer `tests/postman_collection.json` (5 requêtes prêtes) |

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
  -d '{"category":"Appartements","size":110,"room_count":3,"bathroom_count":1,"city":"Nabeul","region":"Hammamet"}'
```

Sous Windows (PowerShell) :

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/predict -Method Post -ContentType "application/json" `
  -Body '{"category":"Appartements","size":110,"room_count":3,"bathroom_count":1,"city":"Nabeul","region":"Hammamet"}'
```
