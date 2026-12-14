"""
Configuration commune : chemins, règles de nettoyage, variables du modèle, validation.
Partagée par les scripts d'analyse et d'entraînement et par l'API.
"""
from pathlib import Path

# --- Chemins -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Property_Prices_in_Tunisia.csv"   # Kaggle, annonces tayara.tn
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "resultats"
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "modele_prix_immobilier.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# --- Périmètre de l'étude ------------------------------------------------------
# On étudie les biens résidentiels mis en vente : les locations sont un autre marché
# (prix mensuels) et les terrains n'ont ni surface ni pièces renseignées.
TYPE_ANNONCE = "À Vendre"
CATEGORIES = ["Appartements", "Maisons et Villas"]

# --- Règles de nettoyage (bornes de vraisemblance) -----------------------------
PRIX_MIN, PRIX_MAX = 30_000, 5_000_000        # en dinars (DT)
SURFACE_MIN, SURFACE_MAX = 30, 1500           # en m²
PRIX_M2_MIN, PRIX_M2_MAX = 200, 8000          # en DT/m²
PIECES_MAX = 10
MIN_ANNONCES_VILLE = 15   # une ville moins fréquente est regroupée dans « autres »

# --- Variables -----------------------------------------------------------------
TARGET = "price"
NUM_FEATURES = ["size", "room_count", "bathroom_count"]
CAT_FEATURES = ["category", "city", "region"]
FEATURES = NUM_FEATURES + CAT_FEATURES

FEATURE_LABELS = {
    "size": "Surface (m²)",
    "room_count": "Nombre de pièces",
    "bathroom_count": "Nombre de salles de bain",
    "category": "Type de bien",
    "city": "Gouvernorat",
    "region": "Ville / quartier",
    "price": "Prix (DT)",
}

# Règles de validation des entrées de l'API : (type, minimum, maximum)
VALIDATION_RULES = {
    "size": (float, SURFACE_MIN, SURFACE_MAX),
    "room_count": (int, 1, PIECES_MAX),
    "bathroom_count": (int, 1, 8),
}
