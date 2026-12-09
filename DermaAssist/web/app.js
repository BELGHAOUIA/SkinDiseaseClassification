// DermaAssist — interface (JavaScript sans framework)
// Les dossiers patients restent dans le navigateur (localStorage) ; seule la photo est envoyée au serveur local.

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const app = $("#app");
const STORE_KEY = "dermaassist.records.v1";

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 0) => (v == null ? "—" : (100 * v).toFixed(d).replace(".", ",") + " %");
const dateFR = (iso) => new Date(iso).toLocaleString("fr-FR", { dateStyle: "short", timeStyle: "short" });
const confBadge = { "élevée": "ok", "moyenne": "warn", "faible": "err" };

const LOCALISATIONS = ["Visage", "Cuir chevelu", "Cou", "Tronc", "Bras", "Main", "Jambe", "Pied", "Organes génitaux", "Muqueuse", "Autre"];
const SYMPTOMES = ["Démangeaisons", "Douleur", "Brûlure", "Saignement", "Suintement", "Évolution récente", "Lésion qui s'étend"];
const CONDUITES = ["Surveillance / contrôle", "Traitement prescrit", "Examen complémentaire (dermatoscopie, biopsie…)", "Orientation vers un dermatologue", "Urgence", "Autre"];

let STATUS = null;          // réponse /api/status
let CLASSES = null;         // réponse /api/classes
let CURRENT_FILE = null;    // photo choisie dans « Nouvelle analyse »

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------
async function api(path, opts = {}, timeoutMs = 180000) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(path, { ...opts, signal: ctrl.signal });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || `Erreur ${r.status}`);
    return body;
  } catch (e) {
    if (e.name === "AbortError") throw new Error("Le serveur met trop de temps à répondre.");
    if (e instanceof TypeError) throw new Error("Serveur local injoignable : vérifiez que « python app/server.py » tourne.");
    throw e;
  } finally {
    clearTimeout(t);
  }
}

async function refreshStatus() {
  const pill = $("#server-status");
  try {
    STATUS = await api("/api/status", {}, 8000);
    if (STATUS.ready) {
      pill.className = "status-pill " + (STATUS.model.demo ? "warn" : "ok");
      pill.textContent = STATUS.model.demo ? "● Mode démo" : "● Modèle prêt";
      if (!CLASSES) CLASSES = await api("/api/classes");
    } else if (STATUS.loading) {
      pill.className = "status-pill warn"; pill.textContent = "● Chargement du modèle…";
    } else {
      pill.className = "status-pill err"; pill.textContent = "● Modèle indisponible";
    }
  } catch {
    STATUS = null; pill.className = "status-pill err"; pill.textContent = "● Serveur arrêté";
  }
  return STATUS;
}

// ---------------------------------------------------------------------------
// Stockage local
// ---------------------------------------------------------------------------
const Store = {
  all() { try { return JSON.parse(localStorage.getItem(STORE_KEY)) || []; } catch { return []; } },
  saveAll(list) {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(list)); return true; }
    catch { toast("Stockage du navigateur plein : supprimez ou exportez d'anciens dossiers."); return false; }
  },
  get(id) { return this.all().find((r) => r.id === id); },
  put(rec) { const l = this.all(); const i = l.findIndex((r) => r.id === rec.id); i >= 0 ? (l[i] = rec) : l.unshift(rec); return this.saveAll(l); },
  remove(id) { this.saveAll(this.all().filter((r) => r.id !== id)); },
};

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("show"), 3500);
}

// Redimensionne / compresse une image (data URL ou File) en JPEG
function compress(src, max = 448, q = 0.85) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => {
      const s = Math.min(1, max / Math.max(img.width, img.height));
      const c = document.createElement("canvas");
      c.width = Math.round(img.width * s); c.height = Math.round(img.height * s);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      res(c.toDataURL("image/jpeg", q));
    };
    img.onerror = rej;
    img.src = typeof src === "string" ? src : URL.createObjectURL(src);
  });
}
const dataUrlToBlob = async (u) => (await fetch(u)).blob();

// ---------------------------------------------------------------------------
// Routeur
// ---------------------------------------------------------------------------
const routes = { "": viewHome, analyse: viewNew, resultat: viewResult, rapport: viewReport, historique: viewHistory, modele: viewModel };
async function router() {
  const [name, id] = location.hash.replace(/^#\/?/, "").split("/");
  $$(".topbar nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === (name || "home")));
  const view = routes[name] || viewHome;
  app.innerHTML = "";
  await view(id);
  app.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", router);

// ---------------------------------------------------------------------------
// ACCUEIL
// ---------------------------------------------------------------------------
async function viewHome() {
  const s = await refreshStatus();
  const m = s?.model;
  const recs = Store.all();
  let etat;
  if (!s) etat = `<div class="alert high"><strong>Serveur arrêté.</strong> Lancez <code>python app/server.py</code> (ou <code>lancer.bat</code>) puis rechargez la page.</div>`;
  else if (s.loading) etat = `<div class="loader"><div class="spin"></div>Chargement du modèle en cours (30 s à 2 min au premier lancement)…</div>`;
  else if (!s.ready) etat = `<div class="alert high"><strong>Modèle indisponible.</strong><br>${esc(s.error)}<br><small>Placez <code>vit_finetuned.keras</code> dans le dossier <code>model/</code> du projet puis relancez le serveur. Pour tester l'interface sans modèle : <code>python app/server.py --demo</code>.</small></div>`;
  else if (m.demo) etat = `<div class="alert medium"><strong>Mode démo :</strong> les résultats sont fictifs. Placez le fichier du modèle dans <code>model/</code> et relancez sans <code>--demo</code>.</div>`;
  else etat = `<div class="alert info">Modèle chargé : <strong>${esc(m.name)}</strong> — ${m.n_classes} classes.</div>`;

  app.innerHTML = `
    <section class="card">
      <div class="grid g2" style="align-items:center">
        <div>
          <h1>Aide au diagnostic des maladies de la peau</h1>
          <p class="muted">Envoyez la photo d'une lésion : le modèle propose les <strong>3 diagnostics les plus probables</strong> avec leur pourcentage,
          montre <strong>quelles zones de l'image</strong> ont guidé sa décision, puis le médecin <strong>valide ou corrige</strong>.</p>
          <div class="row" style="margin-top:18px">
            <a class="btn big" href="#/analyse">Nouvelle analyse</a>
            <a class="btn ghost" href="#/historique">Historique (${recs.length})</a>
          </div>
        </div>
        <div class="principle"><span style="font-size:2rem" aria-hidden="true">⚕</span>
          <div><strong>L'IA propose, le médecin décide.</strong><br>Chaque dossier reste « en attente de validation médicale » tant que le médecin n'a pas enregistré sa décision.</div>
        </div>
      </div>
    </section>
    <section class="card">${etat}
      ${m ? `<div class="grid g4" style="margin-top:14px">
        <div class="kpi"><div class="v">${pct(m.test_accuracy, 1)}</div><div class="l">Accuracy sur le test</div></div>
        <div class="kpi"><div class="v">${pct(m.test_top3, 1)}</div><div class="l">Bon diagnostic dans le top 3</div></div>
        <div class="kpi"><div class="v">${m.test_f1_macro != null ? m.test_f1_macro.toFixed(2).replace(".", ",") : "—"}</div><div class="l">F1 macro (22 classes)</div></div>
        <div class="kpi"><div class="v">${m.test_images ?? "—"}</div><div class="l">Images de test</div></div>
      </div>` : ""}
    </section>
    <section class="grid g3" style="margin-top:18px">
      <div class="card"><h3>1. Dossier et photo</h3><p class="muted">Identifiant pseudonymisé, contexte clinique et photo nette de la lésion. Rien ne quitte votre ordinateur.</p></div>
      <div class="card"><h3>2. Proposition + explication</h3><p class="muted">Top 3 avec probabilités, fiabilité du modèle par maladie et carte d'occlusion des zones décisives.</p></div>
      <div class="card"><h3>3. Décision du médecin</h3><p class="muted">Confirmation ou correction, conduite à tenir, rapport imprimable et suivi de l'accord médecin / IA.</p></div>
    </section>
    <p class="help" style="margin-top:18px">${esc(s?.disclaimer || "")}</p>`;
  if (s?.loading) setTimeout(() => location.hash.replace(/^#\/?/, "") === "" && router(), 4000);
}

// ---------------------------------------------------------------------------
// NOUVELLE ANALYSE
// ---------------------------------------------------------------------------
async function viewNew() {
  await refreshStatus();
  CURRENT_FILE = null;
  const d = new Date();
  const code = `P-${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}-${String(Store.all().length + 1).padStart(3, "0")}`;
  app.innerHTML = `
    <h1>Nouvelle analyse</h1>
    <div class="principle" style="margin-bottom:18px"><span aria-hidden="true">🔒</span>
      <div>Utilisez un <strong>identifiant pseudonymisé</strong> (pas de nom). Les informations du patient restent dans ce navigateur ; seule la photo est analysée par le serveur local.</div></div>
    <form id="f" class="grid g2" novalidate>
      <section class="card">
        <h2>1. Dossier patient</h2>
        <div class="grid g2">
          <div class="field"><label for="code">Identifiant patient</label><input id="code" type="text" value="${code}" required></div>
          <div class="field"><label for="age">Âge</label><input id="age" type="number" min="0" max="120" placeholder="ans"></div>
          <div class="field"><label for="sexe">Sexe</label><select id="sexe"><option value="">—</option><option>Femme</option><option>Homme</option><option>Autre</option></select></div>
          <div class="field"><label for="loc">Localisation de la lésion</label><select id="loc"><option value="">—</option>${LOCALISATIONS.map((l) => `<option>${l}</option>`).join("")}</select></div>
          <div class="field"><label for="anc">Ancienneté</label><select id="anc"><option value="">—</option><option>Moins d'une semaine</option><option>1 à 4 semaines</option><option>1 à 6 mois</option><option>Plus de 6 mois</option></select></div>
        </div>
        <div class="field"><label>Symptômes</label><div class="checks">${SYMPTOMES.map((s, i) => `<label><input type="checkbox" name="sym" value="${s}" id="sym${i}"> ${s}</label>`).join("")}</div></div>
        <div class="field"><label for="ant">Antécédents / remarques</label><textarea id="ant" placeholder="Traitements en cours, allergies, antécédents familiaux…"></textarea></div>
      </section>
      <section class="card">
        <h2>2. Photo de la lésion</h2>
        <div id="drop" class="dropzone" tabindex="0" role="button" aria-label="Choisir une photo">
          <strong>Glissez une photo ici</strong> ou cliquez pour choisir un fichier<br><small>JPEG ou PNG, 15 Mo maximum</small>
        </div>
        <input id="file" type="file" accept="image/*" hidden>
        <input id="cam" type="file" accept="image/*" capture="environment" hidden>
        <div class="row" style="margin-top:10px"><button type="button" class="btn ghost small" id="btn-cam">📷 Prendre une photo (mobile)</button></div>
        <div id="preview"></div>
        <details style="margin-top:14px"><summary>Conseils de prise de vue</summary>
          <ul class="muted"><li>Lumière naturelle, sans flash ni filtre.</li><li>Lésion centrée, nette, qui occupe une bonne partie de l'image.</li><li>Photo prise de face, à 10–20 cm.</li><li>Une seule lésion par photo.</li></ul></details>
        <div class="field" style="margin-top:14px"><label class="radio-line"><input type="checkbox" id="consent"> Le patient a donné son accord pour l'utilisation de cette photo.</label></div>
        <div id="err"></div>
        <button class="btn big" id="go" type="submit" style="width:100%;margin-top:6px" disabled>Analyser la photo</button>
        <div id="busy"></div>
      </section>
    </form>`;

  const drop = $("#drop"), file = $("#file"), cam = $("#cam");
  const pick = (f) => f && setPhoto(f);
  drop.onclick = () => file.click();
  drop.onkeydown = (e) => (e.key === "Enter" || e.key === " ") && file.click();
  $("#btn-cam").onclick = () => cam.click();
  file.onchange = () => pick(file.files[0]);
  cam.onchange = () => pick(cam.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); pick(e.dataTransfer.files[0]); };
  const upd = () => ($("#go").disabled = !(CURRENT_FILE && $("#consent").checked));
  $("#consent").onchange = upd;

  async function setPhoto(f) {
    if (!f.type.startsWith("image/")) return toast("Ce fichier n'est pas une image.");
    if (f.size > 15 * 1024 * 1024) return toast("Image trop lourde (15 Mo maximum).");
    CURRENT_FILE = f;
    const url = URL.createObjectURL(f);
    const q = await qualite(url);
    $("#preview").innerHTML = `<div class="preview"><img src="${url}" alt="Photo choisie">
      <div><strong>${esc(f.name)}</strong><br><small>${q.w} × ${q.h} px — ${(f.size / 1024 / 1024).toFixed(1)} Mo</small>
      <ul class="quality">${q.msgs.map((m) => `<li>${m}</li>`).join("")}</ul>
      <button type="button" class="btn ghost small" id="chg">Changer de photo</button></div></div>`;
    $("#chg").onclick = () => file.click();
    upd();
  }

  $("#f").onsubmit = async (e) => {
    e.preventDefault();
    if (!CURRENT_FILE) return;
    if (!STATUS?.ready) return ($("#err").innerHTML = `<div class="alert high">Le modèle n'est pas prêt (voir l'accueil).</div>`);
    $("#go").disabled = true; $("#err").innerHTML = "";
    $("#busy").innerHTML = `<div class="loader" style="margin-top:12px"><div class="spin"></div>Analyse en cours…</div>`;
    try {
      const fd = new FormData(); fd.append("file", CURRENT_FILE);
      const r = await api("/api/predict", { method: "POST", body: fd });
      const rec = {
        id: "D" + Date.now().toString(36),
        createdAt: new Date().toISOString(),
        patient: {
          code: $("#code").value.trim() || code, age: $("#age").value, sexe: $("#sexe").value,
          localisation: $("#loc").value, anciennete: $("#anc").value,
          symptomes: $$("input[name=sym]:checked").map((c) => c.value), antecedents: $("#ant").value.trim(),
        },
        photo: await compress(CURRENT_FILE, 448),
        analyzed: await compress(r.image_png, 384, 0.9),
        analysis: { id: r.analysis_id, model: r.model, prediction: r.prediction, warnings: r.warnings, disclaimer: r.disclaimer, duration_s: r.duration_s },
        explanations: {},
        decision: null,
      };
      if (Store.put(rec)) location.hash = `#/resultat/${rec.id}`;
    } catch (err) {
      $("#err").innerHTML = `<div class="alert high">${esc(err.message)}</div>`;
      $("#go").disabled = false;
    } finally { $("#busy").innerHTML = ""; }
  };
}

// Contrôle qualité simple : taille, luminosité, netteté (variance du laplacien)
function qualite(url) {
  return new Promise((res) => {
    const img = new Image();
    img.onload = () => {
      const S = 160, c = document.createElement("canvas"); c.width = c.height = S;
      const ctx = c.getContext("2d"); ctx.drawImage(img, 0, 0, S, S);
      const d = ctx.getImageData(0, 0, S, S).data, g = new Float32Array(S * S);
      let sum = 0;
      for (let i = 0; i < S * S; i++) { g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]; sum += g[i]; }
      const mean = sum / (S * S);
      let lv = 0, lm = 0, n = 0;
      for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) {
        const i = y * S + x, v = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - S] - g[i + S];
        lm += v; lv += v * v; n++;
      }
      const varLap = lv / n - (lm / n) ** 2;
      const msgs = [];
      if (Math.min(img.width, img.height) < 256) msgs.push("⚠️ Résolution faible : la photo risque d'être imprécise.");
      if (mean < 55) msgs.push("⚠️ Photo sombre : améliorez l'éclairage si possible.");
      if (mean > 225) msgs.push("⚠️ Photo surexposée.");
      if (varLap < 60) msgs.push("⚠️ Photo peut-être floue.");
      if (!msgs.length) msgs.push("✅ Qualité correcte (taille, lumière, netteté).");
      res({ w: img.width, h: img.height, msgs });
    };
    img.src = url;
  });
}

// ---------------------------------------------------------------------------
// RÉSULTAT
// ---------------------------------------------------------------------------
async function viewResult(id) {
  const rec = Store.get(id);
  if (!rec) { app.innerHTML = `<div class="card">Dossier introuvable. <a href="#/historique">Retour à l'historique</a></div>`; return; }
  renderDecision.edit = false;
  await refreshStatus();
  const P = rec.analysis.prediction, p = rec.patient;
  const statut = rec.decision ? `<span class="badge ok">Validé par le médecin</span>` : `<span class="badge warn">En attente de validation médicale</span>`;

  app.innerHTML = `
    <div class="row">
      <div><h1 style="margin:0">Dossier ${esc(p.code)}</h1>
      <small>${dateFR(rec.createdAt)} · ${[p.age && p.age + " ans", p.sexe, p.localisation, p.anciennete].filter(Boolean).map(esc).join(" · ") || "contexte non renseigné"}</small></div>
      <span class="spacer"></span>${statut}
      <a class="btn ghost small" href="#/rapport/${rec.id}">Rapport / PDF</a>
    </div>
    ${rec.analysis.warnings.length ? `<div style="margin-top:16px">${rec.analysis.warnings.map((w) => `<div class="alert ${esc(w.level)}">${esc(w.message)}</div>`).join("")}</div>` : ""}

    <div class="section-title"><h2>Proposition de l'IA</h2>
      <span class="badge ${confBadge[P.confidence_level] || ""}">Confiance ${esc(P.confidence_level)}</span>
      <small class="muted">Écart entre les 2 premières propositions : ${pct(P.margin_top1_top2)}</small></div>
    <div class="grid" style="grid-template-columns:220px 1fr;align-items:start">
      <img src="${rec.photo}" alt="Photo de la lésion" style="width:100%;border-radius:12px;border:1px solid var(--line)">
      <div class="top3">${P.top3.map((t) => carteTop(t)).join("")}</div>
    </div>
    <p class="help">Confiance « faible » : plusieurs maladies restent plausibles, l'examen clinique est déterminant. La <span class="tip" title="Rappel : parmi les vrais cas de cette maladie dans le jeu de test, la part que le modèle a retrouvée. Précision : quand le modèle propose cette maladie, la part de fois où il avait raison.">fiabilité par maladie</span> est mesurée sur ${rec.analysis.model.test_images ?? "les"} images de test.</p>

    <details class="card" style="margin-top:6px"><summary>Voir les probabilités des 22 maladies</summary>
      <div class="probas" style="margin-top:14px">${P.all.map((a) => `<span>${esc(a.label)}</span><div class="bar"><span style="width:${(100 * a.probability).toFixed(1)}%"></span></div><span class="num">${pct(a.probability, 1)}</span>`).join("")}</div>
    </details>

    <div class="section-title"><h2>Pourquoi cette proposition ?</h2><small class="muted">Explicabilité par occlusion</small></div>
    <section class="card" id="explain"></section>

    <div class="section-title"><h2>Décision du médecin</h2><small class="muted">obligatoire pour clôturer le dossier</small></div>
    <section class="card" id="decision"></section>

    <div class="row no-print" style="margin-top:24px">
      <a class="btn ghost" href="#/historique">← Historique</a><span class="spacer"></span>
      <button class="btn danger small" id="del">Supprimer ce dossier</button>
    </div>`;

  $("#del").onclick = () => { if (confirm("Supprimer définitivement ce dossier ?")) { Store.remove(rec.id); location.hash = "#/historique"; } };
  renderExplain(rec);
  renderDecision(rec);
}

function carteTop(t) {
  const rel = t.test_recall != null
    ? `Sur le test, le modèle retrouve <strong>${pct(t.test_recall)}</strong> des cas de cette maladie${t.test_precision != null ? ` ; quand il la propose, il a raison <strong>${pct(t.test_precision)}</strong> du temps` : ""}.`
    : "Fiabilité par classe non disponible (model_card.json absent).";
  return `<article class="pred ${t.rank === 1 ? "first" : ""}">
    <div class="rank">Proposition ${t.rank}</div>
    <div class="name">${esc(t.label)}</div><span class="badge teal">${esc(t.family)}</span>
    <div class="pct">${pct(t.probability)}</div>
    <div class="bar"><span style="width:${(100 * t.probability).toFixed(1)}%"></span></div>
    <div class="reliab">${rel}</div></article>`;
}

// ---- Explicabilité
async function renderExplain(rec, classIndex, grid) {
  const box = $("#explain");
  const P = rec.analysis.prediction;
  classIndex ??= rec.explainClass ?? P.top3[0].class_index;
  grid ??= rec.explainGrid ?? 8;
  const key = `${classIndex}_${grid}`;
  const choix = `<div class="row" style="margin-bottom:14px">
      <span class="muted">Expliquer :</span>
      <div class="segmented" id="cls">${P.top3.map((t) => `<button data-i="${t.class_index}" class="${t.class_index === classIndex ? "on" : ""}">${t.rank}. ${esc(t.label)}</button>`).join("")}</div>
      <span class="muted">Précision :</span>
      <div class="segmented" id="grd">${[[4, "Rapide"], [8, "Standard"], [16, "Fine"]].map(([g, l]) => `<button data-g="${g}" class="${g === grid ? "on" : ""}">${l} (${g}×${g})</button>`).join("")}</div>
    </div>`;
  const bind = () => {
    $$("#cls button").forEach((b) => (b.onclick = () => renderExplain(rec, +b.dataset.i, grid)));
    $$("#grd button").forEach((b) => (b.onclick = () => renderExplain(rec, classIndex, +b.dataset.g)));
  };

  const ex = rec.explanations[key];
  if (!ex) {
    box.innerHTML = choix + `<div class="loader"><div class="spin"></div><div>Calcul de la carte d'explicabilité : ${grid * grid + 1} prédictions du modèle.<br><small>De quelques secondes à environ une minute selon l'ordinateur.</small></div></div>`;
    bind();
    try {
      const r = await api(`/api/explain/${rec.analysis.id}?class_index=${classIndex}&grid=${grid}`, {}, 600000);
      const fresh = Store.get(rec.id) || rec;
      fresh.explanations[key] = {
        ...r, heatmap: await compress(r.heatmap_png, 384, 0.9), overlay: await compress(r.overlay_png, 384, 0.9),
        heatmap_png: undefined, overlay_png: undefined,
      };
      fresh.explainClass = classIndex; fresh.explainGrid = grid;
      Store.put(fresh); Object.assign(rec, fresh);
      return renderExplain(rec, classIndex, grid);
    } catch (e) {
      const expire = /expir|introuvable|404/i.test(e.message);
      box.innerHTML = choix + `<div class="alert medium">${esc(e.message)}</div>` +
        (expire ? `<button class="btn" id="reana">Réanalyser la photo enregistrée</button>` : `<button class="btn ghost" id="retry">Réessayer</button>`);
      bind();
      $("#retry") && ($("#retry").onclick = () => renderExplain(rec, classIndex, grid));
      $("#reana") && ($("#reana").onclick = () => reanalyser(rec));
      return;
    }
  }
  rec.explainClass = classIndex; rec.explainGrid = grid;

  const n = ex.grid_size, cell = 100 / n;
  const rects = ex.grid.flatMap((row, i) => row.map((v, j) =>
    `<rect x="${j * cell}" y="${i * cell}" width="${cell}" height="${cell}"><title>Zone (${i + 1}, ${j + 1}) — importance ${pct(v)} — baisse de probabilité si masquée : ${pct(ex.prob_drop[i][j], 1)}</title></rect>`)).join("");
  box.innerHTML = choix + `
    <div class="viewer">
      <div>
        <div class="stage" id="stage">
          <img src="${rec.analyzed}" alt="Image analysée (128 × 128 px)">
          <img id="heat" src="${ex.heatmap}" alt="Carte de chaleur" style="opacity:.45">
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" id="gridsvg" aria-hidden="true">${rects}</svg>
        </div>
        <div class="row" style="margin-top:10px">
          <div class="segmented" id="mode"><button data-o="0">Image</button><button data-o="100">Carte</button><button data-o="45" class="on">Superposition</button></div>
          <label class="radio-line" style="margin:0"><input type="checkbox" id="showgrid" checked> Grille</label>
        </div>
        <div class="row" style="margin-top:10px"><label for="op" style="margin:0">Opacité</label><input type="range" id="op" min="0" max="100" value="45" style="flex:1"></div>
        <div style="margin-top:10px"><div class="legend"></div><div class="row" style="justify-content:space-between;font-size:.8rem" ><span>peu important</span><span>très important</span></div></div>
      </div>
      <div>
        <h3>Zones décisives pour « ${esc(ex.label)} » (${pct(ex.reference_probability)})</h3>
        <p>${esc(ex.text)}</p>
        <table><tr><th>Zone (ligne, colonne)</th><th class="num">Importance</th><th class="num">Baisse si masquée</th></tr>
          ${ex.top_regions.map((z) => `<tr><td>(${z.row + 1}, ${z.col + 1})</td><td class="num">${pct(z.importance)}</td><td class="num">${pct(z.prob_drop, 1)}</td></tr>`).join("")}</table>
        <div class="alert info" style="margin-top:14px"><strong>Comment lire cette carte ?</strong><br>
          Chaque carré de l'image est caché à tour de rôle et on regarde de combien la probabilité baisse. Les zones rouges sont celles sans lesquelles le modèle « n'y croit plus ».
          Elle montre <em>où</em> le modèle regarde, pas <em>pourquoi</em> médicalement. Si le rouge est hors de la lésion (fond, vêtement, bord de l'image), la proposition est à considérer avec prudence.</div>
        <small class="muted">Calculée en ${ex.duration_s ?? "?"} s · méthode d'occlusion, grille ${n}×${n}</small>
      </div>
    </div>`;
  bind();
  const heat = $("#heat"), op = $("#op");
  const setOp = (v) => { heat.style.opacity = v / 100; op.value = v; $$("#mode button").forEach((b) => b.classList.toggle("on", +b.dataset.o === +v)); };
  op.oninput = () => setOp(op.value);
  $$("#mode button").forEach((b) => (b.onclick = () => setOp(b.dataset.o)));
  $("#showgrid").onchange = (e) => ($("#gridsvg").style.display = e.target.checked ? "" : "none");
}

async function reanalyser(rec) {
  try {
    toast("Nouvelle analyse de la photo enregistrée…");
    const fd = new FormData(); fd.append("file", await dataUrlToBlob(rec.photo), "photo.jpg");
    const r = await api("/api/predict", { method: "POST", body: fd });
    rec.analysis = { id: r.analysis_id, model: r.model, prediction: r.prediction, warnings: r.warnings, disclaimer: r.disclaimer, duration_s: r.duration_s };
    rec.analyzed = await compress(r.image_png, 384, 0.9);
    rec.explanations = {}; delete rec.explainClass;
    Store.put(rec); router();
  } catch (e) { toast(e.message); }
}

// ---- Décision du médecin
function renderDecision(rec) {
  const box = $("#decision");
  const P = rec.analysis.prediction, d = rec.decision;
  const allClasses = CLASSES || P.all.map((a) => ({ class_id: a.class_id, label: a.label }));

  if (d && !renderDecision.edit) {
    box.className = "card decision-done";
    box.innerHTML = `
      <div class="row"><h3 style="margin:0">Diagnostic retenu : ${esc(d.label)}</h3><span class="spacer"></span>${accordBadge(rec)}</div>
      <p style="margin-top:10px"><strong>Conduite à tenir :</strong> ${esc(d.conduite || "—")} · <strong>Certitude :</strong> ${esc(d.certitude || "—")}</p>
      ${d.commentaire ? `<p><strong>Commentaire :</strong> ${esc(d.commentaire)}</p>` : ""}
      <small class="muted">Validé par ${esc(d.medecin)} le ${dateFR(d.date)}</small>
      <div class="row" style="margin-top:14px"><button class="btn ghost small" id="edit">Modifier la décision</button><a class="btn small" href="#/rapport/${rec.id}">Voir le rapport</a></div>`;
    $("#edit").onclick = () => { renderDecision.edit = true; renderDecision(rec); };
    return;
  }
  box.className = "card";
  const sel = d?.choice;
  box.innerHTML = `
    <form id="dec">
      <div class="field"><label>Diagnostic retenu par le médecin</label>
        ${P.top3.map((t) => `<label class="radio-line"><input type="radio" name="dx" value="top:${t.class_id}" ${sel === "top:" + t.class_id ? "checked" : ""}> Confirmer la proposition ${t.rank} : <strong>${esc(t.label)}</strong> (${pct(t.probability)})</label>`).join("")}
        <label class="radio-line"><input type="radio" name="dx" value="other" ${sel === "other" ? "checked" : ""}> Autre maladie de la liste :
          <select id="other" style="width:auto;max-width:280px">${allClasses.map((c) => `<option value="${esc(c.class_id)}" ${d?.class_id === c.class_id && sel === "other" ? "selected" : ""}>${esc(c.label)}</option>`).join("")}</select></label>
        <label class="radio-line"><input type="radio" name="dx" value="free" ${sel === "free" ? "checked" : ""}> Diagnostic hors liste : <input type="text" id="free" style="width:auto;flex:1" value="${sel === "free" ? esc(d.label) : ""}" placeholder="préciser"></label>
      </div>
      <div class="grid g3">
        <div class="field"><label for="cond">Conduite à tenir</label><select id="cond">${CONDUITES.map((c) => `<option ${d?.conduite === c ? "selected" : ""}>${c}</option>`).join("")}</select></div>
        <div class="field"><label for="cert">Certitude du médecin</label><select id="cert">${["Élevée", "Moyenne", "Faible"].map((c) => `<option ${d?.certitude === c ? "selected" : ""}>${c}</option>`).join("")}</select></div>
        <div class="field"><label for="med">Médecin (nom ou identifiant)</label><input type="text" id="med" value="${esc(d?.medecin || localStorage.getItem("dermaassist.medecin") || "")}" required></div>
      </div>
      <div class="field"><label for="com">Commentaire clinique</label><textarea id="com">${esc(d?.commentaire || "")}</textarea></div>
      <div id="decerr"></div>
      <button class="btn" type="submit">Valider la décision</button>
      ${d ? `<button class="btn ghost" type="button" id="cancel">Annuler</button>` : ""}
    </form>`;
  $("#cancel") && ($("#cancel").onclick = () => { renderDecision.edit = false; renderDecision(rec); });
  $("#dec").onsubmit = (e) => {
    e.preventDefault();
    const v = $("input[name=dx]:checked")?.value, med = $("#med").value.trim();
    let class_id = null, label = null;
    if (!v) return ($("#decerr").innerHTML = `<div class="alert medium">Choisissez un diagnostic.</div>`);
    if (!med) return ($("#decerr").innerHTML = `<div class="alert medium">Indiquez le nom ou l'identifiant du médecin.</div>`);
    if (v.startsWith("top:")) { class_id = v.slice(4); label = P.all.find((a) => a.class_id === class_id)?.label; }
    else if (v === "other") { class_id = $("#other").value; label = allClasses.find((c) => c.class_id === class_id)?.label; }
    else { label = $("#free").value.trim(); if (!label) return ($("#decerr").innerHTML = `<div class="alert medium">Précisez le diagnostic hors liste.</div>`); }
    localStorage.setItem("dermaassist.medecin", med);
    rec.decision = { choice: v, class_id, label, conduite: $("#cond").value, certitude: $("#cert").value, commentaire: $("#com").value.trim(), medecin: med, date: new Date().toISOString() };
    renderDecision.edit = false;
    if (Store.put(rec)) { toast("Décision enregistrée."); router(); }
  };
}

function accord(rec) {
  const d = rec.decision; if (!d) return null;
  const top = rec.analysis.prediction.top3.map((t) => t.class_id);
  return { top1: d.class_id === top[0], top3: d.class_id != null && top.includes(d.class_id) };
}
function accordBadge(rec) {
  const a = accord(rec); if (!a) return `<span class="badge warn">En attente</span>`;
  return a.top1 ? `<span class="badge ok">Accord avec la proposition 1</span>` : a.top3 ? `<span class="badge teal">Diagnostic dans le top 3</span>` : `<span class="badge err">Désaccord avec l'IA</span>`;
}

// ---------------------------------------------------------------------------
// RAPPORT
// ---------------------------------------------------------------------------
async function viewReport(id) {
  const rec = Store.get(id);
  if (!rec) { app.innerHTML = `<div class="card">Dossier introuvable.</div>`; return; }
  const P = rec.analysis.prediction, p = rec.patient, d = rec.decision, m = rec.analysis.model;
  const ex = rec.explanations[`${rec.explainClass ?? P.top3[0].class_index}_${rec.explainGrid ?? 8}`] || Object.values(rec.explanations)[0];
  app.innerHTML = `
    <div class="row no-print" style="margin-bottom:16px"><a class="btn ghost" href="#/resultat/${rec.id}">← Retour au dossier</a><span class="spacer"></span><button class="btn" onclick="window.print()">Imprimer / enregistrer en PDF</button></div>
    <article class="report">
      ${d ? "" : `<div class="watermark">NON VALIDÉ</div>`}
      <div class="row"><div><h1 style="margin:0">Rapport d'analyse dermatologique</h1><small>DermaAssist — outil pédagogique d'aide à la décision</small></div><span class="spacer"></span><small>Édité le ${dateFR(new Date().toISOString())}</small></div>
      <div class="box"><strong>Patient :</strong> ${esc(p.code)} · ${[p.age && p.age + " ans", p.sexe, p.localisation, p.anciennete].filter(Boolean).map(esc).join(" · ") || "—"}
        ${p.symptomes?.length ? `<br><strong>Symptômes :</strong> ${p.symptomes.map(esc).join(", ")}` : ""}
        ${p.antecedents ? `<br><strong>Antécédents :</strong> ${esc(p.antecedents)}` : ""}
        <br><strong>Date de l'analyse :</strong> ${dateFR(rec.createdAt)}</div>
      <div class="imgs"><figure style="margin:0"><img src="${rec.photo}" alt="Photo"><figcaption><small>Photo de la lésion</small></figcaption></figure>
        ${ex ? `<figure style="margin:0"><img src="${ex.overlay}" alt="Carte d'explicabilité"><figcaption><small>Zones décisives pour « ${esc(ex.label)} » (occlusion ${ex.grid_size}×${ex.grid_size})</small></figcaption></figure>` : ""}</div>
      <div class="box"><h3>Proposition de l'IA (confiance ${esc(P.confidence_level)})</h3>
        <table><tr><th>Rang</th><th>Maladie</th><th class="num">Probabilité</th><th class="num">Rappel du modèle (test)</th></tr>
        ${P.top3.map((t) => `<tr><td>${t.rank}</td><td>${esc(t.label)}</td><td class="num">${pct(t.probability, 1)}</td><td class="num">${pct(t.test_recall)}</td></tr>`).join("")}</table>
        ${rec.analysis.warnings.length ? `<p style="margin-top:10px"><strong>Alertes :</strong> ${rec.analysis.warnings.map((w) => esc(w.message)).join(" ")}</p>` : ""}
      </div>
      <div class="box final"><h3>Décision finale du médecin</h3>
        ${d ? `<p><strong>Diagnostic retenu :</strong> ${esc(d.label)}<br><strong>Conduite à tenir :</strong> ${esc(d.conduite)} · <strong>Certitude :</strong> ${esc(d.certitude)}</p>
          ${d.commentaire ? `<p><strong>Commentaire :</strong> ${esc(d.commentaire)}</p>` : ""}
          <p>Validé par <strong>${esc(d.medecin)}</strong> le ${dateFR(d.date)}</p><p>Signature :</p><br>`
          : `<p><strong>En attente de validation médicale.</strong> Ce document n'a aucune valeur de diagnostic.</p>`}
      </div>
      <p class="help">Modèle : ${esc(m.name)} — accuracy ${pct(m.test_accuracy, 1)}, top 3 ${pct(m.test_top3, 1)} sur ${m.test_images ?? "?"} images de test. ${esc(rec.analysis.disclaimer)}</p>
    </article>`;
}

// ---------------------------------------------------------------------------
// HISTORIQUE
// ---------------------------------------------------------------------------
async function viewHistory() {
  const all = Store.all();
  const val = all.filter((r) => r.decision), acc = val.map(accord);
  const top1 = acc.filter((a) => a.top1).length, top3 = acc.filter((a) => a.top3).length;
  app.innerHTML = `
    <div class="row"><h1 style="margin:0">Historique</h1><span class="spacer"></span>
      <button class="btn ghost small" id="exp-csv">Exporter CSV</button><button class="btn ghost small" id="exp-json">Exporter JSON</button>
      <label class="btn ghost small" style="margin:0">Importer JSON<input type="file" id="imp" accept=".json,application/json" hidden></label></div>
    <div class="grid g4" style="margin:18px 0">
      <div class="kpi"><div class="v">${all.length}</div><div class="l">Dossiers</div></div>
      <div class="kpi"><div class="v">${val.length}</div><div class="l">Validés par un médecin</div></div>
      <div class="kpi"><div class="v">${val.length ? pct(top1 / val.length) : "—"}</div><div class="l">Accord médecin = proposition 1</div></div>
      <div class="kpi"><div class="v">${val.length ? pct(top3 / val.length) : "—"}</div><div class="l">Diagnostic du médecin dans le top 3</div></div>
    </div>
    <section class="card">
      <div class="row" style="margin-bottom:12px"><input type="text" id="q" placeholder="Rechercher (identifiant, maladie, médecin…)" style="flex:1;min-width:220px">
        <select id="st" style="width:auto"><option value="">Tous les statuts</option><option value="wait">En attente</option><option value="ok">Validés</option><option value="dis">Désaccord IA</option></select></div>
      <div style="overflow-x:auto"><table id="tbl"></table></div>
    </section>
    ${all.length ? `<div class="row" style="margin-top:18px"><span class="spacer"></span><button class="btn danger small" id="wipe">Tout supprimer</button></div>` : ""}`;

  const draw = () => {
    const q = $("#q").value.toLowerCase(), st = $("#st").value;
    const rows = all.filter((r) => {
      const a = accord(r);
      if (st === "wait" && r.decision) return false;
      if (st === "ok" && !r.decision) return false;
      if (st === "dis" && !(a && !a.top3)) return false;
      const txt = [r.patient.code, r.analysis.prediction.top3[0].label, r.decision?.label, r.decision?.medecin, r.patient.localisation].join(" ").toLowerCase();
      return txt.includes(q);
    });
    $("#tbl").innerHTML = `<tr><th></th><th>Date</th><th>Patient</th><th>Proposition 1 de l'IA</th><th>Décision du médecin</th><th>Statut</th></tr>` +
      (rows.length ? rows.map((r) => { const t = r.analysis.prediction.top3[0]; return `<tr class="clickable" data-id="${r.id}">
        <td><img class="thumb" src="${r.photo}" alt=""></td><td>${dateFR(r.createdAt)}</td><td><strong>${esc(r.patient.code)}</strong><br><small>${esc(r.patient.localisation || "")}</small></td>
        <td>${esc(t.label)} <small>(${pct(t.probability)})</small></td><td>${r.decision ? esc(r.decision.label) : "—"}</td><td>${accordBadge(r)}</td></tr>`; }).join("")
        : `<tr><td colspan="6" class="muted">Aucun dossier. <a href="#/analyse">Lancer une analyse</a></td></tr>`);
    $$("#tbl tr.clickable").forEach((tr) => (tr.onclick = () => (location.hash = `#/resultat/${tr.dataset.id}`)));
  };
  $("#q").oninput = draw; $("#st").onchange = draw; draw();

  const download = (name, content, type) => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([content], { type })); a.download = name; a.click(); };
  $("#exp-json").onclick = () => download(`dermaassist_${Date.now()}.json`, JSON.stringify(all, null, 2), "application/json");
  $("#exp-csv").onclick = () => {
    const head = ["id", "date", "patient", "age", "sexe", "localisation", "ia_1", "ia_1_proba", "ia_2", "ia_2_proba", "ia_3", "ia_3_proba", "confiance", "decision_medecin", "conduite", "medecin", "accord_top1", "dans_top3"];
    const lines = all.map((r) => { const t = r.analysis.prediction.top3, a = accord(r) || {};
      return [r.id, r.createdAt, r.patient.code, r.patient.age, r.patient.sexe, r.patient.localisation, t[0]?.label, t[0]?.probability, t[1]?.label, t[1]?.probability, t[2]?.label, t[2]?.probability,
        r.analysis.prediction.confidence_level, r.decision?.label, r.decision?.conduite, r.decision?.medecin, a.top1 ?? "", a.top3 ?? ""]
        .map((v) => `"${String(v ?? "").replace(/"/g, '""')}"`).join(";"); });
    download(`dermaassist_${Date.now()}.csv`, "﻿" + [head.join(";"), ...lines].join("\n"), "text/csv");
  };
  $("#imp").onchange = async (e) => {
    try {
      const data = JSON.parse(await e.target.files[0].text());
      if (!Array.isArray(data)) throw new Error();
      const ids = new Set(all.map((r) => r.id));
      const merged = [...data.filter((r) => r.id && r.analysis && !ids.has(r.id)), ...all];
      if (Store.saveAll(merged)) { toast(`${merged.length - all.length} dossier(s) importé(s).`); router(); }
    } catch { toast("Fichier JSON invalide."); }
  };
  $("#wipe") && ($("#wipe").onclick = () => { if (confirm("Supprimer TOUS les dossiers de ce navigateur ? Pensez à exporter avant.")) { Store.saveAll([]); router(); } });
}

// ---------------------------------------------------------------------------
// LE MODÈLE
// ---------------------------------------------------------------------------
async function viewModel() {
  await refreshStatus();
  if (!STATUS?.ready) { app.innerHTML = `<div class="card"><h1>Le modèle</h1><div class="alert high">Modèle non chargé : ${esc(STATUS?.error || "serveur arrêté ou en cours de chargement.")}</div></div>`; return; }
  const card = await api("/api/model-card"), m = card.info;
  const classes = (CLASSES || []).map((c) => ({ ...c }));
  const color = (v) => (v == null ? "" : v >= 0.75 ? "background:#e4f3ea;color:#2e7d4f" : v >= 0.6 ? "background:#fff3dc;color:#8a5600" : "background:#fde8e6;color:#b3261e");
  let sortKey = "recall", asc = true;

  app.innerHTML = `
    <h1>Le modèle</h1>
    <section class="card">
      <div class="grid g2">
        <div><h2>${esc(m.name)}</h2>
          <p><strong>Architecture :</strong> ${esc(card.architecture || "—")}</p>
          <p><strong>Données :</strong> ${esc(card.dataset || "—")}</p>
          <p><strong>Entrée :</strong> ${esc(card.input || "image RGB 128 × 128")}</p></div>
        <div class="grid g2">
          <div class="kpi"><div class="v">${pct(m.test_accuracy, 1)}</div><div class="l">Accuracy</div></div>
          <div class="kpi"><div class="v">${pct(m.test_top3, 1)}</div><div class="l">Top 3</div></div>
          <div class="kpi"><div class="v">${m.test_f1_macro?.toFixed(3).replace(".", ",") ?? "—"}</div><div class="l">F1 macro</div></div>
          <div class="kpi"><div class="v">${m.n_classes}</div><div class="l">Maladies</div></div>
        </div>
      </div>
    </section>
    ${card.comparison ? `<section class="card"><h2>Pourquoi ce modèle ?</h2><p class="muted">Comparaison des modèles testés pendant le projet (jeu de test, 1 546 images).</p>
      <table><tr><th>Modèle</th><th class="num">Accuracy</th><th class="num">Top 3</th><th class="num">F1 macro</th></tr>
      ${card.comparison.map((c) => `<tr ${c.model.includes("ViT fine") ? 'style="font-weight:700;background:#e3f0ef"' : ""}><td>${esc(c.model)}</td><td class="num">${pct(c.accuracy, 1)}</td><td class="num">${pct(c.top3, 1)}</td><td class="num">${c.f1_macro.toFixed(3).replace(".", ",")}</td></tr>`).join("")}</table></section>` : ""}
    <section class="card"><h2>Fiabilité par maladie</h2>
      <p class="muted"><strong>Rappel</strong> : part des vrais cas retrouvés. <strong>Précision</strong> : part des propositions correctes. Cliquez sur un titre de colonne pour trier.</p>
      <div style="overflow-x:auto"><table id="ct"></table></div></section>
    <section class="card"><h2>Explicabilité : la méthode d'occlusion</h2>
      <p>Pour chaque image, on masque successivement chaque carré d'une grille (4×4, 8×8 ou 16×16) avec la couleur moyenne de l'image, et on mesure la baisse de probabilité de la maladie proposée.
      Plus la baisse est forte, plus la zone est importante pour la décision. La méthode ne dépend pas de l'architecture : elle fonctionne aussi bien pour un CNN que pour un Vision Transformer.</p></section>
    ${card.limits ? `<section class="card"><h2>Limites et précautions</h2><ul>${card.limits.map((l) => `<li>${esc(l)}</li>`).join("")}</ul></section>` : ""}`;

  const draw = () => {
    const s = [...classes].sort((a, b) => { const x = a[sortKey] ?? -1, y = b[sortKey] ?? -1; return (typeof x === "string" ? x.localeCompare(y) : x - y) * (asc ? 1 : -1); });
    const h = (k, l, num) => `<th class="sortable ${num ? "num" : ""}" data-k="${k}">${l}${sortKey === k ? (asc ? " ▲" : " ▼") : ""}</th>`;
    $("#ct").innerHTML = `<tr>${h("label", "Maladie")}${h("family", "Famille")}${h("recall", "Rappel", 1)}${h("precision", "Précision", 1)}${h("f1", "F1", 1)}${h("support", "Images test", 1)}</tr>` +
      s.map((c) => `<tr><td>${esc(c.label)}</td><td><small>${esc(c.family)}</small></td>
        <td class="num"><span class="cell-score" style="${color(c.recall)}">${pct(c.recall)}</span></td>
        <td class="num"><span class="cell-score" style="${color(c.precision)}">${pct(c.precision)}</span></td>
        <td class="num">${c.f1 != null ? c.f1.toFixed(2).replace(".", ",") : "—"}</td><td class="num">${c.support ?? "—"}</td></tr>`).join("");
    $$("#ct th.sortable").forEach((th) => (th.onclick = () => { asc = sortKey === th.dataset.k ? !asc : true; sortKey = th.dataset.k; draw(); }));
  };
  draw();
}

// ---------------------------------------------------------------------------
refreshStatus().then(router);
setInterval(refreshStatus, 15000);
