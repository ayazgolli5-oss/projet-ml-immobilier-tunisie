"""
Chargement et nettoyage du jeu de données « Property Prices in Tunisia ».
Utilisé par l'analyse exploratoire et par l'entraînement, pour que les deux
travaillent exactement sur les mêmes données.
"""
import numpy as np
import pandas as pd

import config as cfg


def charger_brut(chemin=cfg.DATA_PATH):
    return pd.read_csv(chemin)


def nettoyer(df, verbose=True):
    """Applique les étapes de nettoyage et renvoie (données propres, journal des étapes)."""
    etapes = [("Jeu de données brut", len(df))]

    # log_price = log10(price) : c'est la cible déguisée. La garder serait de la
    # « fuite de données » (le modèle verrait la réponse). On la supprime.
    df = df.drop(columns=["log_price"], errors="ignore")

    df = df[df["type"] == cfg.TYPE_ANNONCE]
    etapes.append(("Annonces de vente uniquement (locations retirées)", len(df)))

    df = df[df["category"].isin(cfg.CATEGORIES)]
    etapes.append(("Appartements et maisons/villas uniquement", len(df)))

    # -1 code une valeur manquante dans ce jeu (surtout pour les terrains)
    manquant = (df[cfg.NUM_FEATURES] == -1).any(axis=1)
    df = df[~manquant]
    etapes.append(("Sans valeur manquante (codée -1)", len(df)))

    df = df.drop_duplicates()
    etapes.append(("Sans doublons (annonces publiées plusieurs fois)", len(df)))

    prix_m2 = df["price"] / df["size"]
    masque = (
        df["price"].between(cfg.PRIX_MIN, cfg.PRIX_MAX)
        & df["size"].between(cfg.SURFACE_MIN, cfg.SURFACE_MAX)
        & prix_m2.between(cfg.PRIX_M2_MIN, cfg.PRIX_M2_MAX)
        & (df["room_count"] <= cfg.PIECES_MAX)
    )
    df = df[masque]
    etapes.append(("Sans valeurs aberrantes (prix, surface, prix/m², pièces)", len(df)))

    df = df.astype({"room_count": int, "bathroom_count": int}).reset_index(drop=True)
    if verbose:
        for nom, n in etapes:
            print(f"  {nom:<58} {n:>6} annonces")
    return df, etapes


def charger_propre(chemin=cfg.DATA_PATH, verbose=True):
    return nettoyer(charger_brut(chemin), verbose=verbose)
