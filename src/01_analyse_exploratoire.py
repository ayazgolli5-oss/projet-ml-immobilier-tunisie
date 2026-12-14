"""
Étape 1 — Analyse et description du jeu de données « Property Prices in Tunisia »
(annonces immobilières publiées sur tayara.tn).

Produit :
  - figures/fig01 ... fig09 (graphiques Seaborn)
  - resultats/analyse_exploratoire.txt (description et interprétation)

Utilisation :  python src/01_analyse_exploratoire.py
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

import config as cfg
from preparation import charger_brut, nettoyer

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110
fmt_dt = lambda v: f"{v:,.0f} DT".replace(",", " ")
MILLIERS = FuncFormatter(lambda v, _: f"{v / 1000:,.0f} k".replace(",", " "))  # axes en milliers de DT


class Journal:
    def __init__(self):
        self.buffer = io.StringIO()

    def titre(self, texte):
        self.ecrire("\n" + "=" * 78 + f"\n{texte}\n" + "=" * 78)

    def ecrire(self, texte=""):
        print(texte)
        self.buffer.write(str(texte) + "\n")


def sauver_figure(nom):
    plt.tight_layout()
    plt.savefig(cfg.FIG_DIR / nom, bbox_inches="tight")
    plt.close("all")
    print(f"  -> figures/{nom}")


def main():
    cfg.FIG_DIR.mkdir(exist_ok=True)
    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    j = Journal()

    # =========================================================== 1. Données brutes
    brut = charger_brut()
    j.titre("1. DESCRIPTION DU JEU DE DONNÉES BRUT")
    j.ecrire(f"Source : Kaggle « Property Prices in Tunisia », annonces récupérées sur tayara.tn")
    j.ecrire(f"{brut.shape[0]} annonces, {brut.shape[1]} colonnes")
    j.ecrire("\nAperçu :")
    j.ecrire(brut.head(8).to_string())

    j.titre("2. TYPES DE VARIABLES")
    descr = {
        "category": "catégorielle — type de bien (7 catégories)",
        "room_count": "numérique discrète — nombre de pièces",
        "bathroom_count": "numérique discrète — nombre de salles de bain",
        "size": "numérique continue — surface en m²",
        "type": "catégorielle — À Vendre / À Louer",
        "price": "numérique continue — prix en dinars (CIBLE)",
        "city": "catégorielle — gouvernorat (24 modalités)",
        "region": "catégorielle — ville ou quartier (257 modalités)",
        "log_price": "numérique — log10(price), simple transformation de la cible",
    }
    for col in brut.columns:
        j.ecrire(f"  {col:<15} {str(brut[col].dtype):<8} {brut[col].nunique():>6} valeurs distinctes  {descr.get(col, '')}")
    j.ecrire("\nRépartition des annonces :")
    j.ecrire(pd.crosstab(brut["category"], brut["type"], margins=True, margins_name="Total").to_string())
    j.ecrire("\nRemarque : log_price n'est pas une vraie variable explicative, c'est le prix "
             "lui-même (log10). L'utiliser donnerait au modèle la réponse : c'est une fuite de "
             "données. Elle est supprimée.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    ordre = brut["category"].value_counts().index
    sns.countplot(data=brut, y="category", hue="type", order=ordre, ax=axes[0])
    axes[0].set_title("Annonces par catégorie et type")
    axes[0].set_xlabel("Nombre d'annonces"); axes[0].set_ylabel("")
    villes = brut["city"].value_counts()
    sns.barplot(x=villes.values[:12], y=villes.index[:12], color="#4472c4", ax=axes[1])
    axes[1].set_title("Les 12 gouvernorats les plus représentés")
    axes[1].set_xlabel("Nombre d'annonces")
    sauver_figure("fig01_repartition_annonces.png")

    # =========================================================== 3. Manquants
    j.titre("3. VALEURS MANQUANTES")
    j.ecrire(f"Valeurs NaN : {int(brut.isna().sum().sum())}. Mais le jeu code les valeurs "
             "manquantes par -1 :")
    manq = (brut[cfg.NUM_FEATURES] == -1).groupby(brut["category"]).mean().mul(100).round(1)
    j.ecrire(manq.to_string())
    j.ecrire("Toutes les valeurs -1 viennent des « Terrains et Fermes » (un terrain n'a ni "
             "pièces ni salle de bain, et sa surface n'est pas renseignée). Les appartements et "
             "maisons sont complets : aucune imputation n'est nécessaire sur notre périmètre.")
    plt.figure(figsize=(8, 4.2))
    sns.heatmap(manq, annot=True, fmt=".0f", cmap="Reds", cbar_kws={"label": "% de valeurs = -1"})
    plt.title("Pourcentage de valeurs manquantes (codées -1) par catégorie")
    plt.xlabel(""); plt.ylabel("")
    sauver_figure("fig02_valeurs_manquantes.png")

    # =========================================================== 4. Nettoyage
    j.titre("4. NETTOYAGE ET PÉRIMÈTRE DE L'ÉTUDE")
    j.ecrire("Périmètre : appartements et maisons/villas À VENDRE (marché le plus homogène ; "
             "les loyers sont mensuels et les terrains n'ont pas de surface).")
    vente = brut[(brut["type"] == cfg.TYPE_ANNONCE) & brut["category"].isin(cfg.CATEGORIES)]
    j.ecrire("\nPrix les plus élevés avant nettoyage (erreurs de saisie évidentes) :")
    j.ecrire(vente.nlargest(5, "price")[["category", "size", "price", "city", "region"]].to_string())
    j.ecrire("-> 4 milliards de DT pour une maison : prix probablement saisi en millimes.")
    j.ecrire("\nPrix les plus bas :")
    j.ecrire(vente.nsmallest(5, "price")[["category", "size", "price", "city", "region"]].to_string())
    j.ecrire("-> 10 000 DT pour 1 000 m² à Carthage : acompte ou prix au m² saisi par erreur.")
    j.ecrire(f"\nRègles appliquées : prix entre {fmt_dt(cfg.PRIX_MIN)} et {fmt_dt(cfg.PRIX_MAX)} ; "
             f"surface entre {cfg.SURFACE_MIN} et {cfg.SURFACE_MAX} m² ; prix au m² entre "
             f"{cfg.PRIX_M2_MIN} et {cfg.PRIX_M2_MAX} DT ; au plus {cfg.PIECES_MAX} pièces.")
    j.ecrire("\nÉtapes du nettoyage :")
    df, etapes = nettoyer(brut, verbose=False)
    for nom, n in etapes:
        j.ecrire(f"  {nom:<58} {n:>6}")
    j.ecrire(f"\nJeu final : {len(df)} annonces ({len(df) / len(vente):.0%} des ventes "
             "d'appartements et maisons).")

    plt.figure(figsize=(9, 4.5))
    noms = [e[0].split(" (")[0] for e in etapes]
    sns.barplot(x=[e[1] for e in etapes], y=noms, color="#70ad47")
    for i, (_, n) in enumerate(etapes):
        plt.text(n, i, f" {n}", va="center")
    plt.xlabel("Nombre d'annonces restantes"); plt.ylabel("")
    plt.title("Étapes du nettoyage des données")
    sauver_figure("fig03_etapes_nettoyage.png")

    # =========================================================== 5. Cible
    j.titre("5. VARIABLE CIBLE : LE PRIX")
    y = df["price"]
    j.ecrire(f"Moyenne : {fmt_dt(y.mean())}   Médiane : {fmt_dt(y.median())}")
    j.ecrire(f"Min : {fmt_dt(y.min())}   Max : {fmt_dt(y.max())}")
    j.ecrire(f"Asymétrie : {y.skew():.2f} (prix)  ->  {np.log(y).skew():.2f} (log du prix)")
    j.ecrire("Le prix est très étalé vers la droite (quelques villas très chères). Son "
             "logarithme est presque symétrique : le modèle apprendra log(prix).")
    j.ecrire("\nPrix médian par type de bien :")
    j.ecrire(df.groupby("category")["price"].agg(["count", "median"]).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.histplot(data=df, x="price", hue="category", bins=60, ax=axes[0], element="step")
    axes[0].set_title(f"Distribution du prix (asymétrie = {y.skew():.1f})")
    axes[0].set_xlabel("Prix (milliers de DT)"); axes[0].set_ylabel("Nombre d'annonces")
    axes[0].xaxis.set_major_formatter(MILLIERS)
    sns.histplot(data=df.assign(log_prix=np.log(y)), x="log_prix", hue="category", bins=50,
                 ax=axes[1], element="step", kde=True)
    axes[1].set_title(f"Distribution de log(prix) (asymétrie = {np.log(y).skew():.2f})")
    axes[1].set_xlabel("log(prix)"); axes[1].set_ylabel("Nombre d'annonces")
    sauver_figure("fig04_distribution_prix.png")

    # =========================================================== 6. Relations
    j.titre("6. RELATIONS ENTRE VARIABLES ET CORRÉLATIONS")
    num = df[cfg.NUM_FEATURES + ["price"]].assign(log_size=np.log(df["size"]), log_price=np.log(df["price"]))
    corr = num.corr()
    j.ecrire("Corrélations de Pearson :")
    j.ecrire(corr.round(3).to_string())
    j.ecrire(f"\nCorrélation surface / prix : {corr.loc['size', 'price']:.2f} ; "
             f"log(surface) / log(prix) : {corr.loc['log_size', 'log_price']:.2f}")
    j.ecrire("En échelle log-log, la corrélation est un peu plus forte et surtout le nuage "
             "devient régulier : la dispersion ne grossit plus avec la taille du bien et les "
             "grandes villas n'écrasent plus le reste (fig06). Le prix suit une loi puissance "
             "de la surface : on utilisera log(surface) pour prédire log(prix).")
    j.ecrire(f"Pièces / surface : r = {corr.loc['room_count', 'size']:.2f} ; salles de bain / "
             f"surface : r = {corr.loc['bathroom_count', 'size']:.2f}. Variables liées mais pas "
             "redondantes (|r| < 0.8) : on les garde toutes.")

    plt.figure(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True)
    plt.title("Matrice de corrélation (variables numériques)")
    sauver_figure("fig05_heatmap_correlations.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(data=df, x="size", y="price", hue="category", s=12, alpha=0.5, ax=axes[0])
    axes[0].set_title(f"Prix selon la surface (r = {corr.loc['size', 'price']:.2f})")
    axes[0].set_xlabel("Surface (m²)"); axes[0].set_ylabel("Prix (milliers de DT)")
    axes[0].yaxis.set_major_formatter(MILLIERS)
    sns.scatterplot(data=df, x="size", y="price", hue="category", s=12, alpha=0.5, ax=axes[1], legend=False)
    for cat, couleur in zip(cfg.CATEGORIES, sns.color_palette("deep")):
        d = df[df["category"] == cat]
        a, b = np.polyfit(np.log(d["size"]), np.log(d["price"]), 1)
        xs = np.linspace(d["size"].min(), d["size"].max(), 100)
        axes[1].plot(xs, np.exp(b) * xs ** a, color=couleur, lw=2.5, label=f"{cat} : prix ∝ surface^{a:.2f}")
    axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].legend()
    axes[1].set_title(f"Échelle log-log (r = {corr.loc['log_size', 'log_price']:.2f})")
    axes[1].set_xlabel("Surface (m², échelle log)"); axes[1].set_ylabel("Prix (milliers de DT, échelle log)")
    axes[1].yaxis.set_major_formatter(MILLIERS)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    sauver_figure("fig06_prix_surface.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    sns.boxplot(data=df, x="room_count", y="price", hue="category", ax=axes[0], showfliers=False)
    axes[0].set_title("Prix selon le nombre de pièces"); axes[0].set_xlabel("Nombre de pièces")
    axes[0].set_ylabel("Prix (milliers de DT)"); axes[0].yaxis.set_major_formatter(MILLIERS)
    sns.boxplot(data=df[df["bathroom_count"] <= 5], x="bathroom_count", y="price", hue="category",
                ax=axes[1], showfliers=False)
    axes[1].set_title("Prix selon le nombre de salles de bain"); axes[1].set_xlabel("Salles de bain")
    axes[1].set_ylabel("Prix (milliers de DT)"); axes[1].yaxis.set_major_formatter(MILLIERS)
    sauver_figure("fig07_prix_pieces_sdb.png")

    # =========================================================== 7. Géographie
    j.titre("7. EFFET DE LA LOCALISATION")
    df_m2 = df.assign(prix_m2=df["price"] / df["size"])
    stats_g = df_m2.groupby("city")["prix_m2"].agg(["count", "median"]).sort_values("median", ascending=False)
    j.ecrire("Prix médian au m² par gouvernorat :")
    j.ecrire(stats_g.round(0).to_string())
    j.ecrire(f"\nDu simple au {stats_g['median'].max() / stats_g['median'].min():.1f} entre le "
             f"gouvernorat le plus cher ({stats_g.index[0]}) et le moins cher ({stats_g.index[-1]}). "
             "Les gouvernorats côtiers et le Grand Tunis sont les plus chers. Attention : certains "
             "gouvernorats de l'intérieur ont moins de 20 annonces, leurs médianes sont donc "
             "moins fiables.")
    stats_r = df_m2.groupby("region")["prix_m2"].agg(["count", "median"])
    stats_r = stats_r[stats_r["count"] >= 20].sort_values("median", ascending=False)
    j.ecrire("\nVilles/quartiers les plus chers au m² (au moins 20 annonces) :")
    j.ecrire(stats_r.head(10).round(0).to_string())
    j.ecrire("\nÀ l'intérieur d'un même gouvernorat, le quartier compte aussi (ex. La Marsa ou "
             "Carthage contre d'autres quartiers de Tunis) : on garde donc la ville/quartier "
             f"(regroupée en « autres » sous {cfg.MIN_ANNONCES_VILLE} annonces).")

    plt.figure(figsize=(11, 6.5))
    ordre = stats_g.index
    sns.boxplot(data=df_m2, y="city", x="prix_m2", order=ordre, hue="city", hue_order=ordre,
                palette="coolwarm_r", legend=False, showfliers=False)
    xmax = plt.gca().get_xlim()[1]
    for i, (ville, ligne) in enumerate(stats_g.iterrows()):
        plt.text(xmax * 0.99, i, f"n={int(ligne['count'])}", va="center", ha="right", fontsize=8, color="gray")
    plt.xlabel("Prix au m² (DT)"); plt.ylabel("")
    plt.title("Prix au m² par gouvernorat (trié par médiane)")
    sauver_figure("fig08_prix_m2_gouvernorat.png")

    g = sns.pairplot(num[["log_price", "log_size", "room_count", "bathroom_count"]].assign(category=df["category"]),
                     hue="category", corner=True, plot_kws={"s": 8, "alpha": 0.4})
    g.figure.suptitle("Relations deux à deux (échelle log pour prix et surface)", y=1.01)
    g.savefig(cfg.FIG_DIR / "fig09_pairplot.png", bbox_inches="tight")
    plt.close("all")
    print("  -> figures/fig09_pairplot.png")

    j.titre("8. CHOIX DES VARIABLES DU MODÈLE")
    j.ecrire("Variables retenues et justification :")
    j.ecrire("  - size (surface) : variable la plus liée au prix ; utilisée en log.")
    j.ecrire("  - room_count, bathroom_count : apportent une information de confort en plus de la surface.")
    j.ecrire("  - category : à surface égale, une maison/villa (avec terrain) n'a pas le même prix qu'un appartement.")
    j.ecrire("  - city (gouvernorat) et region (ville/quartier) : la localisation fait varier le prix au m² "
             "du simple au quadruple.")
    j.ecrire("Variables écartées : type (constant après filtrage), log_price (fuite de données).")

    (cfg.RESULTS_DIR / "analyse_exploratoire.txt").write_text(j.buffer.getvalue(), encoding="utf-8")
    print("\nRésumé : resultats/analyse_exploratoire.txt")


if __name__ == "__main__":
    main()
