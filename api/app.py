"""
Étape 4 — API Flask : estimation du prix d'un appartement ou d'une maison en Tunisie.

Lancement (depuis la racine du projet) :   python api/app.py
L'API écoute sur http://127.0.0.1:5000 et sert aussi l'application web sur "/".

Routes :
    GET  /api/health       état de l'API
    GET  /api/model-info   modèle, métriques, variables attendues, gouvernorats et villes
    POST /api/predict      estimation pour un bien (objet JSON) ou plusieurs (liste JSON)

Documentation : docs/documentation_api.md
"""
import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config as cfg  # noqa: E402

MAX_LOT = 1000
SEUIL_PEU_ANNONCES = 20

app = Flask(__name__, static_folder=str(cfg.ROOT / "web"), static_url_path="")
app.json.ensure_ascii = False
app.json.sort_keys = False

# --- Chargement du modèle au démarrage -----------------------------------------------
if not cfg.MODEL_PATH.exists():
    sys.exit("Modèle introuvable. Lancez d'abord : python src/02_entrainement_evaluation.py")
MODELE = joblib.load(cfg.MODEL_PATH)
META = json.loads(cfg.METADATA_PATH.read_text(encoding="utf-8"))
GOUVERNORATS = META["gouvernorats"]
BORNES = {v["nom"]: (v["min_donnees"], v["max_donnees"]) for v in META["variables_numeriques"]}
RMSE_LOG = META["metriques_test"]["RMSE_log"]


@app.after_request
def cors(reponse):
    reponse.headers["Access-Control-Allow-Origin"] = "*"
    reponse.headers["Access-Control-Allow-Headers"] = "Content-Type"
    reponse.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return reponse


def dt(v):
    return f"{v:,.0f} DT".replace(",", " ")


# --- Validation ------------------------------------------------------------------------
def valider(bien):
    """Retourne (valeurs propres, erreurs, avertissements) pour un bien."""
    if not isinstance(bien, dict):
        return None, ["chaque bien doit être un objet JSON {\"variable\": valeur, ...}"], []
    propres, erreurs, avert = {}, [], []

    cat = bien.get("category")
    if cat in (None, ""):
        erreurs.append("category : champ obligatoire (\"Appartements\" ou \"Maisons et Villas\")")
    elif cat not in META["types_de_bien"]:
        erreurs.append(f"category : valeur inconnue {cat!r} (\"Appartements\" ou \"Maisons et Villas\")")
    else:
        propres["category"] = cat

    for var, (typ, vmin, vmax) in cfg.VALIDATION_RULES.items():
        brut = bien.get(var)
        if brut in (None, ""):
            erreurs.append(f"{var} : champ obligatoire ({cfg.FEATURE_LABELS[var]})")
            continue
        if isinstance(brut, bool):
            erreurs.append(f"{var} : un nombre est attendu, pas un booléen")
            continue
        try:
            val = float(brut)
        except (TypeError, ValueError):
            erreurs.append(f"{var} : un nombre est attendu (reçu : {brut!r})")
            continue
        if not math.isfinite(val):
            erreurs.append(f"{var} : valeur non finie")
            continue
        if typ is int:
            if not val.is_integer():
                erreurs.append(f"{var} : un nombre entier est attendu (reçu : {brut})")
                continue
            val = int(val)
        if not vmin <= val <= vmax:
            erreurs.append(f"{var} : doit être entre {vmin} et {vmax} (reçu : {brut})")
            continue
        propres[var] = val

    gouv, ville = bien.get("city"), bien.get("region")
    if gouv in (None, ""):
        erreurs.append("city : gouvernorat obligatoire (ex. \"Nabeul\")")
    elif gouv not in GOUVERNORATS:
        erreurs.append(f"city : gouvernorat inconnu {gouv!r}. Valeurs possibles : {', '.join(GOUVERNORATS)}")
    else:
        propres["city"] = gouv
        if ville in (None, ""):
            erreurs.append("region : ville obligatoire (mettre \"Autres villes\" si elle n'est pas dans la liste)")
        elif ville not in GOUVERNORATS[gouv]["villes"]:
            erreurs.append(f"region : {ville!r} n'est pas une ville connue du gouvernorat {gouv}. "
                           f"Valeurs possibles : {', '.join(GOUVERNORATS[gouv]['villes'])}")
        else:
            propres["region"] = ville
        if GOUVERNORATS[gouv]["nb_annonces"] < SEUIL_PEU_ANNONCES:
            avert.append(f"Peu d'annonces pour {gouv} ({GOUVERNORATS[gouv]['nb_annonces']} dans les données "
                         "d'apprentissage) : estimation moins fiable.")

    for var, (bmin, bmax) in BORNES.items():
        if var in propres and not bmin <= propres[var] <= bmax:
            avert.append(f"{cfg.FEATURE_LABELS[var]} = {propres[var]} hors de la plage des données "
                         f"[{bmin:g} ; {bmax:g}] : extrapolation, estimation moins fiable.")
    if "room_count" in propres and "size" in propres and propres["size"] / propres["room_count"] < 10:
        avert.append("Moins de 10 m² par pièce : vérifiez la surface et le nombre de pièces.")
    return propres, erreurs, avert


def resultat(bien, prix, avert):
    m2 = prix / bien["size"]
    ref = GOUVERNORATS[bien["city"]]["prix_m2_median"]
    return {
        "prix_predit": round(prix, 2),
        "devise": "TND",
        "prix_formate": dt(prix),
        "prix_m2_predit": round(m2),
        "prix_m2_median_gouvernorat": ref,
        "comparaison_gouvernorat": f"{(m2 / ref - 1):+.0%} par rapport au prix médian au m² des annonces de {bien['city']}",
        "intervalle_indicatif": {
            "bas": round(prix * math.exp(-RMSE_LOG), 2),
            "haut": round(prix * math.exp(RMSE_LOG), 2),
            "explication": "prix × exp(± RMSE log du test) : environ 2 annonces sur 3 tombent dans cet intervalle",
        },
        "avertissements": avert,
    }


# --- Routes --------------------------------------------------------------------------
@app.get("/")
def accueil():
    return app.send_static_file("index.html")


@app.get("/api/health")
def sante():
    return jsonify({"statut": "ok", "modele_charge": True, "modele": META["nom_modele"]})


@app.get("/api/model-info")
def infos():
    return jsonify({
        "modele": META["nom_modele"],
        "hyperparametres": META["hyperparametres"],
        "date_entrainement": META["date_entrainement"],
        "cible": META["cible"],
        "transformation_cible": META["transformation_cible"],
        "metriques_test": META["metriques_test"],
        "taille_apprentissage": META["n_apprentissage"],
        "taille_test": META["n_test"],
        "variables_numeriques": META["variables_numeriques"],
        "types_de_bien": META["types_de_bien"],
        "gouvernorats": GOUVERNORATS,
        "exemple": META["exemple"],
    })


@app.post("/api/predict")
def predire():
    corps = request.get_json(silent=True)
    if corps is None:
        return jsonify({"erreur": "Corps JSON invalide ou absent (en-tête Content-Type: application/json)."}), 400
    lot = isinstance(corps, list)
    biens = corps if lot else [corps]
    if not biens:
        return jsonify({"erreur": "La liste est vide."}), 400
    if len(biens) > MAX_LOT:
        return jsonify({"erreur": f"Au plus {MAX_LOT} biens par requête."}), 400

    lignes, avertissements, erreurs = [], [], {}
    for i, bien in enumerate(biens):
        propres, err, avert = valider(bien)
        if err:
            erreurs[f"bien_{i}" if lot else "entree"] = err
        lignes.append(propres)
        avertissements.append(avert)
    if erreurs:
        return jsonify({"erreur": "Données d'entrée invalides.", "details": erreurs}), 400

    prix = MODELE.predict(pd.DataFrame(lignes, columns=cfg.FEATURES))
    res = [resultat(b, float(p), a) for b, p, a in zip(lignes, prix, avertissements)]
    if lot:
        return jsonify({"modele": META["nom_modele"], "nombre": len(res), "predictions": res})
    return jsonify({"modele": META["nom_modele"], **res[0], "entree": lignes[0]})


@app.errorhandler(404)
def introuvable(_):
    return jsonify({"erreur": "Route introuvable. Routes : GET /api/health, GET /api/model-info, POST /api/predict"}), 404


@app.errorhandler(405)
def methode(_):
    return jsonify({"erreur": "Méthode HTTP non autorisée pour cette route."}), 405


@app.errorhandler(500)
def interne(_):
    return jsonify({"erreur": "Erreur interne du serveur."}), 500


if __name__ == "__main__":
    print(f"Modèle chargé : {META['nom_modele']}")
    print("Application web : http://127.0.0.1:5000/")
    app.run(host="127.0.0.1", port=5000, debug=False)
