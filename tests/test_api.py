"""
Tests automatiques de l'API (pytest + client de test Flask, sans lancer le serveur).
Lancement depuis la racine du projet :  python -m pytest tests/ -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from app import app  # noqa: E402

BIEN = {"category": "Appartements", "size": 110, "room_count": 3, "bathroom_count": 1,
        "city": "Nabeul", "region": "Hammamet"}


@pytest.fixture
def client():
    app.testing = True
    return app.test_client()


def estimer(client, **modifs):
    return client.post("/api/predict", json={**BIEN, **modifs})


def test_sante(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.get_json()["statut"] == "ok"


def test_infos_modele(client):
    infos = client.get("/api/model-info").get_json()
    assert "Tunis" in infos["gouvernorats"]
    assert "Hammamet" in infos["gouvernorats"]["Nabeul"]["villes"]
    assert 0 < infos["metriques_test"]["R2"] <= 1


def test_estimation_simple(client):
    r = estimer(client)
    assert r.status_code == 200
    d = r.get_json()
    assert d["devise"] == "TND"
    assert 20_000 < d["prix_predit"] < 2_000_000
    assert d["intervalle_indicatif"]["bas"] < d["prix_predit"] < d["intervalle_indicatif"]["haut"]


def test_plus_grand_plus_cher(client):
    petit = estimer(client).get_json()["prix_predit"]
    grand = estimer(client, size=220).get_json()["prix_predit"]
    assert grand > petit


def test_la_marsa_plus_cher_que_le_kef(client):
    marsa = estimer(client, city="Tunis", region="La Marsa").get_json()["prix_predit"]
    kef = estimer(client, city="Le kef", region="Autres villes").get_json()["prix_predit"]
    assert marsa > kef


def test_lot(client):
    r = client.post("/api/predict", json=[BIEN, {**BIEN, "category": "Maisons et Villas", "size": 250}])
    assert r.status_code == 200 and r.get_json()["nombre"] == 2


def test_nombre_en_texte(client):
    assert estimer(client, size="110").status_code == 200


@pytest.mark.parametrize("modifs, attendu", [
    ({"size": 5}, "size"),
    ({"room_count": 2.5}, "entier"),
    ({"bathroom_count": "deux"}, "nombre"),
    ({"category": "Château"}, "category"),
    ({"city": "Paris"}, "gouvernorat inconnu"),
    ({"region": "La Marsa"}, "pas une ville connue"),
])
def test_entrees_invalides(client, modifs, attendu):
    r = estimer(client, **modifs)
    assert r.status_code == 400
    assert attendu in str(r.get_json()["details"])


def test_champ_manquant(client):
    incomplet = {k: v for k, v in BIEN.items() if k != "size"}
    r = client.post("/api/predict", json=incomplet)
    assert r.status_code == 400 and "size" in str(r.get_json()["details"])


def test_json_invalide(client):
    r = client.post("/api/predict", data="pas du json", content_type="application/json")
    assert r.status_code == 400


def test_avertissement_peu_annonces(client):
    d = estimer(client, city="Tozeur", region="Autres villes").get_json()
    assert any("Peu d'annonces" in a for a in d["avertissements"])


def test_route_inconnue(client):
    assert client.get("/api/rien").status_code == 404
