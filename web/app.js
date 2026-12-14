// Étape 5 — Application web : saisie du bien, appel de l'API Flask, affichage de l'estimation.

// Page servie par Flask -> même origine ; page ouverte depuis le disque (file://) -> API locale.
const API = location.protocol === "file:" ? "http://127.0.0.1:5000" : "";
const CHAMPS_NUM = ["size", "room_count", "bathroom_count"];

const $ = (id) => document.getElementById(id);
const form = $("formulaire");
const dinars = (v) => `${Math.round(v).toLocaleString("fr-FR")} DT`;
let gouvernorats = {};
let exemple = null;

// ---------------------------------------------------------------- Initialisation
async function initialiser() {
  try {
    const rep = await fetch(`${API}/api/model-info`);
    if (!rep.ok) throw new Error(`HTTP ${rep.status}`);
    const infos = await rep.json();
    statut(true, "API connectée");
    gouvernorats = infos.gouvernorats;
    exemple = infos.exemple;
    $("info-modele").textContent = infos.modele;
    $("info-r2").textContent = infos.metriques_test.R2.toFixed(3);
    $("info-err").textContent = `${Math.round(infos.metriques_test.erreur_relative_mediane * 100)} %`;
    $("info-n").textContent = infos.taille_apprentissage.toLocaleString("fr-FR");
    $("city").innerHTML = '<option value="">— Choisir —</option>' +
      Object.keys(gouvernorats).map((g) => `<option value="${g}">${g}</option>`).join("");
    remplir(exemple);
  } catch (e) {
    statut(false, "API injoignable");
    erreurs([`Impossible de joindre l'API (${API || location.origin}). Lancez-la avec : python api/app.py`]);
    $("city").innerHTML = '<option value="">API non disponible</option>';
  }
}

function statut(ok, texte) {
  $("statut").className = `statut ${ok ? "ok" : "ko"}`;
  $("statut-texte").textContent = texte;
}

// ---------------------------------------------------------------- Formulaire
function majVilles(villeChoisie = "") {
  const g = gouvernorats[$("city").value];
  const select = $("region");
  if (!g) {
    select.innerHTML = '<option value="">Choisir d\'abord un gouvernorat</option>';
    select.disabled = true;
    $("marche-gouv").textContent = "";
    return;
  }
  select.disabled = false;
  select.innerHTML = g.villes.map((v) => `<option value="${v}">${v}</option>`).join("");
  select.value = g.villes.includes(villeChoisie) ? villeChoisie : g.villes[0];
  $("marche-gouv").textContent =
    `Prix médian des annonces : ${dinars(g.prix_m2_median)}/m² (${g.nb_annonces} annonces)`;
}

function remplir(bien) {
  if (!bien) return;
  form.elements.category.value = bien.category;
  for (const c of CHAMPS_NUM) form.elements[c].value = bien[c];
  $("city").value = bien.city;
  majVilles(bien.region);
}

function lire() {
  const bien = { category: form.elements.category.value };
  for (const c of CHAMPS_NUM) {
    const v = form.elements[c].value.trim();
    bien[c] = v === "" ? null : Number(v);
  }
  bien.city = $("city").value || null;
  bien.region = $("region").value || null;
  return bien;
}

function validerLocalement(bien) {
  const liste = [];
  document.querySelectorAll(".invalide").forEach((el) => el.classList.remove("invalide"));
  for (const c of CHAMPS_NUM) {
    const champ = form.elements[c];
    const nom = document.querySelector(`label[for="${c}"]`).textContent;
    const min = Number(champ.min), max = Number(champ.max);
    if (bien[c] === null || !Number.isFinite(bien[c]) || bien[c] < min || bien[c] > max ||
        (c !== "size" && !Number.isInteger(bien[c]))) {
      liste.push(`${nom} : ${c === "size" ? "nombre" : "nombre entier"} entre ${min} et ${max}`);
      champ.classList.add("invalide");
    }
  }
  if (!bien.city) { liste.push("Gouvernorat : à choisir"); $("city").classList.add("invalide"); }
  return liste;
}

function erreurs(liste) {
  const zone = $("erreurs");
  zone.hidden = !liste.length;
  zone.innerHTML = liste.length
    ? "<strong>À corriger :</strong><ul>" + liste.map((e) => `<li>${echapper(e)}</li>`).join("") + "</ul>"
    : "";
}

function echapper(t) {
  const d = document.createElement("div");
  d.textContent = t;
  return d.innerHTML;
}

// ---------------------------------------------------------------- Appel de l'API
async function estimer(ev) {
  ev.preventDefault();
  const bien = lire();
  const liste = validerLocalement(bien);
  erreurs(liste);
  if (liste.length) { masquer(); return; }

  const bouton = $("bouton-estimer");
  bouton.disabled = true;
  bouton.textContent = "Estimation…";
  $("json-requete").textContent = JSON.stringify(bien, null, 2);
  try {
    const rep = await fetch(`${API}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bien),
    });
    const d = await rep.json();
    $("json-reponse").textContent = JSON.stringify(d, null, 2);
    if (!rep.ok) {
      erreurs([d.erreur, ...(d.details ? Object.values(d.details).flat() : [])]);
      masquer();
      return;
    }
    afficher(d);
    statut(true, "API connectée");
  } catch (e) {
    statut(false, "API injoignable");
    erreurs(["La requête a échoué. Vérifiez que l'API est lancée (python api/app.py)."]);
  } finally {
    bouton.disabled = false;
    bouton.textContent = "Estimer le prix";
  }
}

function afficher(d) {
  $("resultat-vide").hidden = true;
  $("resultat-contenu").hidden = false;
  $("prix").textContent = dinars(d.prix_predit);
  $("prix-m2").textContent = dinars(d.prix_m2_predit);
  $("borne-basse").textContent = dinars(d.intervalle_indicatif.bas);
  $("borne-haute").textContent = dinars(d.intervalle_indicatif.haut);
  $("comparaison").textContent = `📊 ${d.comparaison_gouvernorat} (${dinars(d.prix_m2_median_gouvernorat)}/m²).`;
  $("avertissements").innerHTML = d.avertissements.map((a) => `<li>⚠ ${echapper(a)}</li>`).join("");
}

function masquer() {
  $("resultat-vide").hidden = false;
  $("resultat-contenu").hidden = true;
}

// ---------------------------------------------------------------- Événements
form.addEventListener("submit", estimer);
$("city").addEventListener("change", () => majVilles());
$("bouton-exemple").addEventListener("click", () => { remplir(exemple); erreurs([]); });
$("bouton-vider").addEventListener("click", () => {
  form.reset();
  majVilles();
  document.querySelectorAll(".invalide").forEach((el) => el.classList.remove("invalide"));
  erreurs([]);
  masquer();
});

initialiser();
