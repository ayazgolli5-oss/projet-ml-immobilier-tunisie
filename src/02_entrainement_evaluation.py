"""
Étapes 2 et 3 — Construction, évaluation et sauvegarde du modèle de prédiction du prix
des appartements et maisons à vendre en Tunisie.

  1. Séparation apprentissage / test (80 % / 20 %)
  2. Comparaison de 5 modèles par validation croisée (5 plis) avec recherche des
     meilleurs hyperparamètres (GridSearchCV) :
     régression linéaire, régression polynomiale (degré 2), KNN, arbre de décision,
     forêt aléatoire
  3. Choix du modèle (règle « d'un écart-type » : le plus simple parmi les meilleurs)
  4. Évaluation sur le test : MAE, MSE, RMSE, R², graphique résiduel
  5. Interprétation des paramètres et de l'importance des variables
  6. Sauvegarde du modèle (joblib) et des métadonnées (JSON) pour l'API

Utilisation :  python src/02_entrainement_evaluation.py
"""
import json
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
import sklearn
from scipy import stats
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree

import config as cfg
from preparation import charger_propre

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110
fmt_dt = lambda v: f"{v:,.0f} DT".replace(",", " ")
MILLIERS = FuncFormatter(lambda v, _: f"{v / 1000:,.0f} k".replace(",", " "))


# =============================================================================
# Pipelines
# =============================================================================
def preprocesseur(polynomial=False):
    """log(surface) + pièces + salles de bain -> (termes polynomiaux) -> standardisation ;
    type de bien, gouvernorat, ville -> encodage one-hot."""
    log_surface = ColumnTransformer(
        [("log_surface", FunctionTransformer(np.log, feature_names_out="one-to-one"), ["size"])],
        remainder="passthrough", verbose_feature_names_out=False)
    etapes_num = [("log", log_surface)]
    if polynomial:
        etapes_num.append(("polynome", PolynomialFeatures(degree=2, include_bias=False)))
    etapes_num.append(("standardisation", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(etapes_num), cfg.NUM_FEATURES),
        ("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["category"]),
        ("gouv", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["city"]),
        # les villes/quartiers rares (< 15 annonces) sont regroupées dans une modalité « autres »
        ("ville", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=cfg.MIN_ANNONCES_VILLE,
                                sparse_output=False), ["region"]),
    ])


def modele_complet(estimateur, polynomial=False):
    """Le modèle apprend log(prix) ; la prédiction est reconvertie en dinars (exp)."""
    pipe = Pipeline([("preparation", preprocesseur(polynomial)), ("modele", estimateur)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


P = "regressor__modele__"
BIEN_REF = {"category": "Appartements", "size": 100.0, "room_count": 3, "bathroom_count": 1}
DESCR_REF = "appartement de 100 m², 3 pièces, 1 salle de bain"
# Classés du plus simple au plus complexe (utile pour la règle d'un écart-type)
CANDIDATS = {
    "Régression linéaire": (modele_complet(LinearRegression()), {}),
    "Régression polynomiale (deg. 2)": (modele_complet(Ridge(), polynomial=True),
                                        {P + "alpha": [0.1, 1, 10, 30]}),
    "KNN": (modele_complet(KNeighborsRegressor()),
            {P + "n_neighbors": [5, 10, 15, 25, 40], P + "weights": ["uniform", "distance"]}),
    "Arbre de décision": (modele_complet(DecisionTreeRegressor(random_state=cfg.RANDOM_STATE)),
                          {P + "max_depth": [4, 6, 8, 10, 14], P + "min_samples_leaf": [5, 10, 20, 40]}),
    "Forêt aléatoire": (modele_complet(RandomForestRegressor(n_estimators=300, random_state=cfg.RANDOM_STATE, n_jobs=-1)),
                        {P + "min_samples_leaf": [1, 3, 5], P + "max_features": [0.3, 0.5, 1.0]}),
}


# =============================================================================
# Outils
# =============================================================================
def metriques(y_vrai, y_pred):
    mse = mean_squared_error(y_vrai, y_pred)
    return {
        "MAE": mean_absolute_error(y_vrai, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_vrai, y_pred),
        "RMSE_log": float(np.sqrt(mean_squared_error(np.log(y_vrai), np.log(y_pred)))),
        "R2_log": r2_score(np.log(y_vrai), np.log(y_pred)),
        "erreur_relative_mediane": float(np.median(np.abs(y_vrai - y_pred) / y_vrai)),
    }


def table_markdown(df):
    lignes = ["| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |",
              "|" + "---|" * (len(df.columns) + 1)]
    lignes += ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in df.iterrows()]
    return "\n".join(lignes)


def sauver_figure(nom):
    plt.tight_layout()
    plt.savefig(cfg.FIG_DIR / nom, bbox_inches="tight")
    plt.close("all")
    print(f"  -> figures/{nom}")


def libelle(nom):
    """'num__size' -> 'log(surface)', 'gouv__city_Tunis' -> 'Gouvernorat = Tunis', etc."""
    bloc, var = nom.split("__", 1)
    if bloc == "num":
        return {"size": "log(surface)"}.get(var, var)
    prefixes = {"type": ("category_", "Type = "), "gouv": ("city_", "Gouvernorat = "),
                "ville": ("region_", "Ville = ")}
    p, l = prefixes[bloc]
    return l + var.removeprefix(p).replace("infrequent_sklearn", "autres (rares)")


# =============================================================================
# Programme principal
# =============================================================================
def main():
    for d in (cfg.FIG_DIR, cfg.RESULTS_DIR, cfg.MODEL_DIR):
        d.mkdir(exist_ok=True)
    journal = []

    def log(texte=""):
        print(texte)
        journal.append(str(texte))

    log("Chargement et nettoyage :")
    df, _ = charger_propre()
    X, y = df[cfg.FEATURES], df[cfg.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_STATE)
    log(f"\nApprentissage : {len(X_train)} annonces | Test : {len(X_test)} annonces "
        f"({cfg.TEST_SIZE:.0%} tirées au hasard, random_state={cfg.RANDOM_STATE})")

    # ------------------------------------------------------------- Comparaison
    log("\n=== COMPARAISON DES MODÈLES (validation croisée 5 plis sur l'apprentissage) ===")
    cv = KFold(n_splits=5, shuffle=True, random_state=cfg.RANDOM_STATE)
    resultats, modeles = [], {}
    for nom, (modele, grille) in CANDIDATS.items():
        rech = GridSearchCV(modele, grille, cv=cv, n_jobs=-1, scoring="neg_root_mean_squared_error")
        rech.fit(X_train, y_train)
        i = rech.best_index_
        cv_rmse, cv_std = -rech.cv_results_["mean_test_score"][i], rech.cv_results_["std_test_score"][i]
        meilleur = rech.best_estimator_
        m_tr, m_te = metriques(y_train, meilleur.predict(X_train)), metriques(y_test, meilleur.predict(X_test))
        params = {k.replace(P, ""): v for k, v in rech.best_params_.items()}
        modeles[nom] = (meilleur, params)
        resultats.append({"Modèle": nom, "RMSE CV (DT)": round(cv_rmse), "± écart-type": round(cv_std),
                          "R² apprentissage": round(m_tr["R2"], 3), "R² test": round(m_te["R2"], 3),
                          "MAE test (DT)": round(m_te["MAE"]), "RMSE test (DT)": round(m_te["RMSE"]),
                          "Hyperparamètres": json.dumps(params, ensure_ascii=False) if params else "—"})
        log(f"{nom:<32} RMSE CV = {fmt_dt(cv_rmse):>11} (± {cv_std:,.0f})   R² app. = {m_tr['R2']:.3f}   "
            f"R² test = {m_te['R2']:.3f}   {params or ''}")

    comp = pd.DataFrame(resultats).set_index("Modèle")
    meilleur_nom = comp["RMSE CV (DT)"].idxmin()
    seuil = comp.loc[meilleur_nom, "RMSE CV (DT)"] + comp.loc[meilleur_nom, "± écart-type"]
    nom_choisi = next(n for n in CANDIDATS if comp.loc[n, "RMSE CV (DT)"] <= seuil)
    comp.to_csv(cfg.RESULTS_DIR / "comparaison_modeles.csv")

    log(f"\nMeilleure RMSE en validation croisée : {meilleur_nom} ({fmt_dt(comp.loc[meilleur_nom, 'RMSE CV (DT)'])}).")
    log(f"Règle d'un écart-type : on retient le modèle LE PLUS SIMPLE dont la RMSE CV ne dépasse "
        f"pas {fmt_dt(seuil)} (meilleure RMSE + son écart-type). Les écarts plus petits que la "
        "variabilité entre plis ne sont pas significatifs, et un modèle simple est plus "
        "interprétable et généralise mieux.")
    log(f">>> Modèle retenu : {nom_choisi}")
    log("    (choix fait sur la validation croisée, sans regarder le test, pour une évaluation finale impartiale)")
    modele, params = modeles[nom_choisi]

    plt.figure(figsize=(10, 4.8))
    couleurs = ["#2e7d32" if n == nom_choisi else "#90a4ae" for n in comp.index]
    for i, (n, r) in enumerate(comp.iterrows()):
        plt.errorbar(r["RMSE CV (DT)"], i, xerr=r["± écart-type"], fmt="o", ms=10, capsize=5,
                     color=couleurs[i], ecolor="#455a64")
    plt.yticks(range(len(comp)), comp.index)
    plt.axvline(seuil, color="#c62828", ls="--", lw=1.2, label="seuil de la règle d'un écart-type")
    plt.gca().invert_yaxis()
    plt.xlabel("RMSE en validation croisée (milliers de DT) — plus petit = meilleur")
    plt.gca().xaxis.set_major_formatter(MILLIERS)
    plt.title("Comparaison des modèles : RMSE moyenne ± écart-type sur 5 plis (retenu en vert)")
    plt.legend(loc="upper right")
    sauver_figure("fig10_comparaison_modeles.png")

    # ------------------------------------------------------------- Évaluation
    y_pred = pd.Series(modele.predict(X_test), index=y_test.index)
    m_te, m_tr = metriques(y_test, y_pred), metriques(y_train, modele.predict(X_train))
    log(f"\n=== ÉVALUATION FINALE SUR LE TEST : {nom_choisi} ===")
    noms_m = {"MAE": "MAE (DT)", "MSE": "MSE (DT²)", "RMSE": "RMSE (DT)", "R2": "R²",
              "R2_log": "R² (échelle log)", "erreur_relative_mediane": "Erreur relative médiane"}
    table = pd.DataFrame({"Apprentissage": [m_tr[k] for k in noms_m], "Test": [m_te[k] for k in noms_m]},
                         index=pd.Index(list(noms_m.values()), name="Métrique"))
    aff = table.copy().astype(object)
    for idx in table.index:
        if idx.startswith("R²"):
            aff.loc[idx] = [f"{v:.3f}" for v in table.loc[idx]]
        elif idx.startswith("Erreur"):
            aff.loc[idx] = [f"{v:.1%}" for v in table.loc[idx]]
        else:
            aff.loc[idx] = [f"{v:,.0f}".replace(",", " ") for v in table.loc[idx]]
    log(aff.to_string())
    table.to_csv(cfg.RESULTS_DIR / "metriques_test.csv")

    err_rel = (y_test - y_pred).abs() / y_test
    log("\nInterprétation :")
    log(f"  - MAE = {fmt_dt(m_te['MAE'])} : en moyenne, l'estimation s'écarte de cette somme du prix "
        f"affiché, pour un prix moyen de {fmt_dt(y_test.mean())} ({m_te['MAE'] / y_test.mean():.0%}).")
    log(f"  - Erreur relative médiane = {m_te['erreur_relative_mediane']:.0%} : pour une annonce sur deux, "
        f"l'écart est inférieur à ce pourcentage ; {(err_rel < 0.2).mean():.0%} des annonces sont "
        "estimées à moins de 20 % près.")
    log(f"  - RMSE = {fmt_dt(m_te['RMSE'])}, nettement plus grande que la MAE : quelques grosses erreurs "
        "(surtout sur des villas chères) pèsent lourd, car la RMSE élève les écarts au carré.")
    log(f"  - R² = {m_te['R2']:.3f} : le modèle explique {m_te['R2']:.0%} de la variance des prix "
        f"(R² = {m_te['R2_log']:.3f} sur l'échelle log, celle de l'apprentissage).")
    ecart = m_tr["R2"] - m_te["R2"]
    log(f"  - R² apprentissage {m_tr['R2']:.3f} vs test {m_te['R2']:.3f} : "
        + ("écart faible, pas de surapprentissage." if ecart < 0.1 else "écart notable, léger surapprentissage."))
    log("  - Limite : il s'agit de prix DEMANDÉS dans des annonces (pas de prix de vente réels), sans "
        "information sur l'étage, l'état, la vue, le standing ou l'année de construction. Une partie "
        "de l'écart ne peut donc pas être expliquée avec ces seules variables.")

    residus = y_test - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    ax = axes[0]
    ax.scatter(y_test, y_pred, s=10, alpha=0.5)
    lim = [y_test.min() * 0.9, y_test.max() * 1.1]
    ax.plot(lim, lim, "r--", label="prédiction parfaite")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Prix réel (milliers de DT, échelle log)"); ax.set_ylabel("Prix prédit (milliers de DT, échelle log)")
    ax.xaxis.set_major_formatter(MILLIERS); ax.yaxis.set_major_formatter(MILLIERS)
    ax.set_title(f"Prédit vs réel (R² = {m_te['R2']:.3f})"); ax.legend()
    ax = axes[1]
    ax.scatter(y_pred, residus, s=10, alpha=0.5)
    ax.axhline(0, color="red", ls="--")
    ax.set_xlabel("Prix prédit (milliers de DT)"); ax.set_ylabel("Résidu = réel − prédit (milliers de DT)")
    ax.xaxis.set_major_formatter(MILLIERS); ax.yaxis.set_major_formatter(MILLIERS)
    ax.set_title("Graphique des résidus (en dinars)")
    ax = axes[2]
    res_log = np.log(y_test) - np.log(y_pred)
    ax.scatter(np.log(y_pred), res_log, s=10, alpha=0.5)
    ax.axhline(0, color="red", ls="--")
    lowess = pd.Series(res_log.values, index=np.log(y_pred).values).sort_index().rolling(80, center=True).mean()
    ax.plot(lowess.index, lowess.values, color="orange", lw=2, label="moyenne glissante")
    ax.set_xlabel("log(prix prédit)"); ax.set_ylabel("Résidu (échelle log)")
    ax.set_title("Résidus sur l'échelle log (celle du modèle)"); ax.legend()
    sauver_figure("fig11_residus.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.histplot(res_log, kde=True, ax=axes[0], color="#4472c4")
    axes[0].axvline(0, color="red", ls="--")
    axes[0].set_xlabel("Résidu (échelle log)"); axes[0].set_ylabel("Nombre d'annonces")
    axes[0].set_title(f"Distribution des résidus (moyenne = {res_log.mean():+.3f})")
    stats.probplot(res_log, dist="norm", plot=axes[1])
    axes[1].set_title("Diagramme Q-Q des résidus (log)")
    sauver_figure("fig12_distribution_residus.png")

    log("\nLecture du graphique résiduel :")
    log(f"  - Moyenne des résidus (log) = {res_log.mean():+.3f} : quasi nulle, pas de biais global "
        "(le modèle ne surestime ni ne sous-estime systématiquement).")
    log("  - En dinars, l'éventail des résidus s'élargit avec le prix (forme d'entonnoir) : une erreur "
        "de 10 % vaut 20 000 DT sur un appartement mais 100 000 DT sur une villa. En échelle log, "
        "la dispersion est plus régulière : c'est ce qui justifie d'avoir modélisé log(prix).")
    log("  - Les queues de la distribution sont plus épaisses qu'une loi normale (Q-Q) : quelques "
        "annonces ont un prix très différent de leurs caractéristiques (erreur de saisie restante, "
        "bien d'exception, vendeur trop optimiste).")
    pire = residus.abs().nlargest(6).index
    detail = X_test.loc[pire, ["category", "size", "room_count", "city", "region"]].assign(
        prix_reel=y_test[pire].map(fmt_dt), prix_predit=y_pred[pire].map(fmt_dt))
    log("  - Les plus grosses erreurs :")
    log(detail.to_string())
    pd.DataFrame({"prix_reel": y_test, "prix_predit": y_pred.round(0), "residu": residus.round(0)}) \
        .join(X_test).to_csv(cfg.RESULTS_DIR / "predictions_test.csv")

    # ------------------------------------------------------------- Paramètres
    log(f"\n=== PARAMÈTRES DU MODÈLE RETENU : {nom_choisi} ===")
    log(f"Hyperparamètres (GridSearchCV) : {params if params else "aucun (la régression linéaire n'en a pas)"}")
    estim = modele.regressor_.named_steps["modele"]
    prep = modele.regressor_.named_steps["preparation"]
    noms = [libelle(n) for n in prep.get_feature_names_out()]

    # Effet de la localisation : même bien de référence placé dans chaque lieu (valable pour tout modèle)
    def prix_reference(col):
        lignes = []
        for lieu, d in X_train.groupby(col):
            pred = modele.predict(d.assign(**BIEN_REF))
            lignes.append({col: lieu, "nb_annonces": len(d), "prix_reference": float(np.median(pred))})
        return pd.DataFrame(lignes).set_index(col).sort_values("prix_reference")
    ref_gouv = prix_reference("city")
    ref_ville = prix_reference("region")
    ref_ville = ref_ville[(ref_ville["nb_annonces"] >= cfg.MIN_ANNONCES_VILLE) & (ref_ville.index != "Autres villes")]
    log(f"\nPrix prédit d'un même {DESCR_REF} selon le gouvernorat :")
    log(ref_gouv.assign(prix_reference=ref_gouv["prix_reference"].map(fmt_dt)).to_string())
    log(f"Rapport entre le plus cher et le moins cher : × {ref_gouv['prix_reference'].iloc[-1] / ref_gouv['prix_reference'].iloc[0]:.1f}")
    log(f"\nMême {DESCR_REF}, villes/quartiers les plus chers et les moins chers :")
    extremes = pd.concat([ref_ville.tail(6).iloc[::-1], ref_ville.head(6)])
    log(extremes.assign(prix_reference=extremes["prix_reference"].map(fmt_dt)).to_string())
    ref_gouv.to_csv(cfg.RESULTS_DIR / "prix_reference_gouvernorat.csv")
    ref_ville.to_csv(cfg.RESULTS_DIR / "prix_reference_ville.csv")

    if isinstance(estim, (LinearRegression, Ridge)) and "polynomiale" not in nom_choisi:
        coefs = pd.Series(estim.coef_, index=noms)
        coefs.to_csv(cfg.RESULTS_DIR / "coefficients.csv", header=["coefficient"])
        ecarts = prep.named_transformers_["num"].named_steps["standardisation"].scale_
        log(f"Ordonnée à l'origine (échelle log) : {estim.intercept_:.4f} | {len(coefs)} coefficients")
        b_surface = coefs["log(surface)"] / ecarts[0]
        log("\nVariables numériques (effets à autres caractéristiques égales) :")
        log(f"  log(surface)    coefficient brut = {b_surface:.3f} -> élasticité : +10 % de surface "
            f"= {1.1 ** b_surface - 1:+.1%} sur le prix ; surface doublée = {2 ** b_surface - 1:+.0%}")
        for var, e in zip(["room_count", "bathroom_count"], ecarts[1:]):
            log(f"  {var:<15} +1 = {np.exp(coefs[var] / e) - 1:+.1%} sur le prix")
        type_eff = coefs["Type = Maisons et Villas"] - coefs["Type = Appartements"]
        log(f"  Maison/villa vs appartement (même surface, même lieu) : {np.exp(type_eff) - 1:+.0%}")
        log("  -> Interprétation : la surface annoncée pour une maison inclut souvent le terrain ou "
            "des espaces moins valorisés ; à surface égale, le m² d'appartement (souvent en ville, "
            "neuf, avec ascenseur) se vend donc plus cher. Une salle de bain en plus signale un bien "
            "de meilleur standing, d'où son effet fort, alors qu'une pièce en plus à surface égale "
            "signifie seulement des pièces plus petites (effet faible).")
        fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.1, 1]})
        axes[0].barh(ref_gouv.index, ref_gouv["prix_reference"], color=sns.color_palette("viridis", len(ref_gouv)))
        for i, (g, r) in enumerate(ref_gouv.iterrows()):
            axes[0].text(r["prix_reference"], i, f" {r['prix_reference'] / 1000:.0f} k", va="center", fontsize=8)
        axes[0].set_xlabel("Prix prédit (milliers de DT)"); axes[0].xaxis.set_major_formatter(MILLIERS)
        axes[0].set_title(f"Prix prédit d'un même {DESCR_REF} selon le gouvernorat")
        num_eff = pd.Series({
            "Surface ×2": (2 ** b_surface - 1) * 100,
            "+1 pièce": (np.exp(coefs["room_count"] / ecarts[1]) - 1) * 100,
            "+1 salle de bain": (np.exp(coefs["bathroom_count"] / ecarts[2]) - 1) * 100,
            "Maison/villa (vs appart.)": (np.exp(type_eff) - 1) * 100,
        })
        axes[1].barh(num_eff.index, num_eff.values, color=["#2e7d32" if v > 0 else "#c62828" for v in num_eff.values])
        for i, v in enumerate(num_eff.values):
            axes[1].text(v, i, f" {v:+.0f} %", va="center")
        axes[1].axvline(0, color="black", lw=0.8)
        axes[1].set_xlabel("Effet sur le prix (%)")
        axes[1].set_title("Effet des caractéristiques du bien")
        sauver_figure("fig13_parametres_modele.png")
        log("\nLecture : le modèle est log(prix) = a + b·log(surface) + c·pièces + d·sdb + effets de type "
            "et de lieu. b est une élasticité ; les autres coefficients se lisent en % via exp(coef) − 1. "
            "Les coefficients des gouvernorats et des villes ne se lisent pas séparément (une ville est "
            "toujours dans le même gouvernorat) : on compare plutôt le prix prédit d'un même bien de "
            "référence placé dans chaque lieu.")
    elif isinstance(estim, (DecisionTreeRegressor, RandomForestRegressor)):
        imp = pd.Series(estim.feature_importances_, index=noms)
        grp = imp.groupby(lambda n: n.split(" = ")[0]).sum().sort_values(ascending=False)
        log("Importance (réduction d'impureté) regroupée par variable :")
        log(grp.round(3).to_string())
        if isinstance(estim, DecisionTreeRegressor):
            plt.figure(figsize=(20, 8))
            plot_tree(estim, feature_names=noms, max_depth=2, filled=True, rounded=True, fontsize=9, impurity=False)
            plt.title("Trois premiers niveaux de l'arbre (valeurs = log(prix))")
        else:
            plt.figure(figsize=(8, 5))
            sns.barplot(x=grp.values, y=grp.index, color="#4472c4")
            plt.title("Importance des variables (forêt aléatoire)")
        sauver_figure("fig13_parametres_modele.png")
    else:
        log(f"Modèle sans coefficients directement lisibles ({type(estim).__name__}) : voir l'importance par permutation.")

    perm = permutation_importance(modele, X_test, y_test, n_repeats=15, random_state=cfg.RANDOM_STATE,
                                  scoring="neg_root_mean_squared_error", n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=cfg.FEATURES).sort_values(ascending=False)
    log("\nImportance par permutation (hausse de la RMSE de test quand la variable est mélangée) :")
    log(imp.map(fmt_dt).to_string())
    plt.figure(figsize=(8, 4.5))
    sns.barplot(x=imp.values, y=[cfg.FEATURE_LABELS[v] for v in imp.index], color="#ed7d31")
    plt.xlabel("Hausse de la RMSE quand la variable est mélangée (DT)")
    plt.title("Importance des variables (permutation, jeu de test)")
    sauver_figure("fig14_importance_permutation.png")

    # ------------------------------------------------------------- Sauvegarde
    joblib.dump(modele, cfg.MODEL_PATH)
    prix_m2 = (y_train / X_train["size"]).groupby(X_train["city"])
    # liste des villes par gouvernorat, avec toujours « Autres villes » en dernier
    villes_par_gouv = {
        g: sorted(set(d["region"]) - {"Autres villes"}) + ["Autres villes"]
        for g, d in X_train.groupby("city")
    }
    metadata = {
        "nom_modele": nom_choisi,
        "hyperparametres": params,
        "date_entrainement": datetime.now().isoformat(timespec="seconds"),
        "version_sklearn": sklearn.__version__,
        "cible": "price (prix demandé en dinars tunisiens)",
        "transformation_cible": "log (prédiction reconvertie en DT par exp)",
        "n_apprentissage": len(X_train), "n_test": len(X_test),
        "metriques_test": {k: round(float(v), 4) for k, v in m_te.items()},
        "variables_numeriques": [
            {"nom": v, "libelle": cfg.FEATURE_LABELS[v], "min_donnees": float(X_train[v].min()),
             "max_donnees": float(X_train[v].max()), "mediane": float(X_train[v].median()),
             "min_autorise": cfg.VALIDATION_RULES[v][1], "max_autorise": cfg.VALIDATION_RULES[v][2],
             "entier": cfg.VALIDATION_RULES[v][0] is int}
            for v in cfg.NUM_FEATURES],
        "types_de_bien": cfg.CATEGORIES,
        "gouvernorats": {
            g: {"nb_annonces": int(len(prix_m2.get_group(g))),
                "prix_m2_median": round(float(prix_m2.get_group(g).median())),
                "villes": villes_par_gouv[g]}
            for g in sorted(villes_par_gouv)},
        "exemple": {"category": "Appartements", "size": 110, "room_count": 3, "bathroom_count": 1,
                    "city": "Nabeul", "region": "Hammamet"},
    }
    cfg.METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    assert np.allclose(joblib.load(cfg.MODEL_PATH).predict(X_test), y_pred), "modèle rechargé différent !"
    log(f"\nModèle sauvegardé : {cfg.MODEL_PATH.relative_to(cfg.ROOT)} (rechargement vérifié)")
    log(f"Métadonnées : {cfg.METADATA_PATH.relative_to(cfg.ROOT)}")

    (cfg.RESULTS_DIR / "entrainement_evaluation.txt").write_text("\n".join(journal), encoding="utf-8")
    (cfg.RESULTS_DIR / "tableaux.md").write_text(
        "## Comparaison des modèles\n\n" + table_markdown(comp) +
        "\n\n## Métriques du modèle retenu\n\n" + table_markdown(aff) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
