"""
Inférence et explicabilité — DermaAssist
- Prétraitement identique à l'entraînement (RGB, 128 x 128, pixels 0-255)
- Top-3 avec probabilités (softmax appliqué si le modèle sort des logits, cas du ViT keras-hub)
- Carte d'occlusion (explicabilité)
"""
import base64
import io
import json
import os
from pathlib import Path

import numpy as np

IMG_SIZE = 128

DISCLAIMER = (
    "Outil pédagogique d'aide à la décision, non validé cliniquement. "
    "Il ne remplace pas un examen médical : la décision finale appartient au médecin."
)

LABELS_FR = {
    "Acne": "Acné", "Actinic_Keratosis": "Kératose actinique", "Benign_tumors": "Tumeurs bénignes",
    "Bullous": "Dermatoses bulleuses", "Candidiasis": "Candidose", "DrugEruption": "Éruption médicamenteuse",
    "Eczema": "Eczéma", "Infestations_Bites": "Infestations et piqûres", "Lichen": "Lichen",
    "Lupus": "Lupus", "Moles": "Grains de beauté (nævus)", "Psoriasis": "Psoriasis", "Rosacea": "Rosacée",
    "Seborrh_Keratoses": "Kératoses séborrhéiques", "SkinCancer": "Cancer de la peau",
    "Sun_Sunlight_Damage": "Dommages solaires", "Tinea": "Dermatophytose (teigne)",
    "Unknown_Normal": "Peau normale / non classée", "Vascular_Tumors": "Tumeurs vasculaires",
    "Vasculitis": "Vascularite", "Vitiligo": "Vitiligo", "Warts": "Verrues",
}
FAMILLES = {
    "Inflammatoire": ["Acne", "Rosacea", "Eczema", "Psoriasis", "Lichen", "DrugEruption"],
    "Infectieuse / parasitaire": ["Candidiasis", "Tinea", "Warts", "Infestations_Bites"],
    "Auto-immune / vasculaire": ["Lupus", "Vasculitis", "Bullous", "Vitiligo"],
    "Lésion / tumeur": ["Moles", "Benign_tumors", "Vascular_Tumors", "Seborrh_Keratoses",
                        "Actinic_Keratosis", "SkinCancer"],
    "Autre": ["Sun_Sunlight_Damage", "Unknown_Normal"],
}
FAMILLE_DE = {c: f for f, cs in FAMILLES.items() for c in cs}
CLASSES_VIGILANCE = {"SkinCancer": "maligne", "Actinic_Keratosis": "précancéreuse"}
SEUIL_VIGILANCE = 0.15


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def charger_image(data: bytes) -> np.ndarray:
    from PIL import Image, ImageOps
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def vers_probabilites(sortie) -> np.ndarray:
    s = np.asarray(sortie, dtype=np.float64)
    if s.min() < 0 or np.abs(s.sum(axis=-1) - 1).max() > 1e-3:
        e = np.exp(s - s.max(axis=-1, keepdims=True))
        s = e / e.sum(axis=-1, keepdims=True)
    return s


def colormap_jet(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def png_base64(arr: np.ndarray, taille: int = 384) -> str:
    from PIL import Image
    img = Image.fromarray(np.asarray(arr).astype(np.uint8)).resize((taille, taille), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def niveau_confiance(p1: float, marge: float) -> str:
    if p1 >= 0.60 and marge >= 0.25:
        return "élevée"
    if p1 >= 0.35:
        return "moyenne"
    return "faible"


# ---------------------------------------------------------------------------
# Modèle de démonstration (quand le vrai modèle n'est pas encore installé)
# ---------------------------------------------------------------------------
class ModeleDemo:
    """Faux modèle déterministe : permet de tester l'interface sans le fichier .keras."""

    def __init__(self, n_classes: int):
        rng = np.random.default_rng(7)
        self.W = rng.normal(0, 1, (4 * 4 * 3, n_classes))

    def predict(self, images, batch_size=32, verbose=0):
        x = np.asarray(images, dtype=np.float32) / 255.0
        n = x.shape[0]
        f = x.reshape(n, 4, IMG_SIZE // 4, 4, IMG_SIZE // 4, 3).mean(axis=(2, 4)).reshape(n, -1)
        f = (f - f.mean(axis=1, keepdims=True)) * 25
        return f @ self.W



# ---------------------------------------------------------------------------
# Modèle TFLite (vit_model.tflite / vit_model_quant.tflite)
# ---------------------------------------------------------------------------
# Le modèle exporté en TFLite ne contient PAS le prétraitement de keras-hub :
# on le refait ici (redimensionnement à la taille d'entrée du modèle + normalisation).
MODES_PRETRAITEMENT = {
    "vit": "pixels / 127.5 - 1  -> [-1, 1]  (ViT keras-hub, par défaut)",
    "unit": "pixels / 255       -> [0, 1]",
    "raw": "pixels 0-255 sans changement",
    "imagenet": "(pixels / 255 - moyenne ImageNet) / écart-type ImageNet",
}


class ModeleTFLite:
    def __init__(self, chemin, mode="vit", threads=None):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import warnings
            import tensorflow as tf
            warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")
            Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=str(chemin), num_threads=threads or os.cpu_count())
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        shape = list(self.inp["shape"])
        self.h, self.w = int(shape[1]), int(shape[2])
        self.batch_variable = int(self.inp.get("shape_signature", self.inp["shape"])[0]) == -1
        self.batch_actuel = int(shape[0])
        self.mode = mode
        print(f"TFLite : entrée {[int(v) for v in shape]} {np.dtype(self.inp['dtype']).name}, "
              f"sortie {[int(v) for v in self.out['shape']]}, lot variable : {self.batch_variable}, "
              f"prétraitement « {mode} »")

    def pretraiter(self, images):
        import tensorflow as tf
        x = tf.image.resize(np.asarray(images, np.float32), (self.h, self.w), method="bilinear").numpy()
        if self.mode == "vit":
            x = x / 127.5 - 1.0
        elif self.mode == "unit":
            x = x / 255.0
        elif self.mode == "imagenet":
            x = (x / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        dt = self.inp["dtype"]
        if dt in (np.uint8, np.int8):                      # modèle entièrement quantifié
            echelle, zero = self.inp["quantization"]
            x = np.round(x / echelle + zero)
            x = np.clip(x, np.iinfo(dt).min, np.iinfo(dt).max)
        return x.astype(dt)

    def _invoke(self, x):
        if x.shape[0] != self.batch_actuel:
            self.it.resize_tensor_input(self.inp["index"], list(x.shape))
            self.it.allocate_tensors()
            self.inp = self.it.get_input_details()[0]
            self.out = self.it.get_output_details()[0]
            self.batch_actuel = x.shape[0]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"]).astype(np.float32)
        if self.out["dtype"] in (np.uint8, np.int8):
            echelle, zero = self.out["quantization"]
            y = (y - zero) * echelle
        return y

    def predict(self, images, batch_size=16, verbose=0):
        x = self.pretraiter(images)
        res = []
        if self.batch_variable:
            for i in range(0, len(x), batch_size):
                try:
                    res.append(self._invoke(x[i:i + batch_size]))
                except Exception:               # taille de lot refusée -> image par image
                    self.batch_variable = False
                    res.append(np.concatenate([self._invoke(x[j:j + 1]) for j in range(i, min(i + batch_size, len(x)))]))
        else:
            res = [self._invoke(x[j:j + 1]) for j in range(len(x))]
        return np.concatenate(res)

# ---------------------------------------------------------------------------
# Prédicteur
# ---------------------------------------------------------------------------
class Predicteur:
    def __init__(self, model, classes, model_card=None, nom="ViT-Base/16 fine-tuné", demo=False):
        self.model = model
        self.classes = list(classes)
        self.card = model_card or {}
        self.nom = self.card.get("model_name", nom)
        self.demo = demo
        self.par_classe = {c["class_id"]: c for c in self.card.get("classes", [])}

    def probabilites(self, images: np.ndarray) -> np.ndarray:
        out = self.model.predict(images.astype(np.float32), batch_size=16, verbose=0)
        p = vers_probabilites(out)
        if p.shape[-1] != len(self.classes):
            raise ValueError(f"Le modèle sort {p.shape[-1]} classes, mais class_names.json en contient "
                             f"{len(self.classes)}.")
        return p

    def info(self) -> dict:
        g = self.card.get("global", {})
        return {
            "name": self.nom + (" (MODE DÉMO)" if self.demo else ""),
            "demo": self.demo,
            "input_size": IMG_SIZE,
            "n_classes": len(self.classes),
            "test_accuracy": g.get("accuracy"),
            "test_top3": g.get("top3"),
            "test_f1_macro": g.get("f1_macro"),
            "test_images": g.get("n_test"),
        }

    # -- 1) Prédiction (rapide)
    def predire(self, image: np.ndarray) -> dict:
        proba = self.probabilites(image[None])[0]
        ordre = np.argsort(-proba)
        p1, p2 = float(proba[ordre[0]]), float(proba[ordre[1]])
        top3 = []
        for rang, i in enumerate(ordre[:3], start=1):
            cid = self.classes[int(i)]
            fiab = self.par_classe.get(cid, {})
            top3.append({
                "rank": rang, "class_index": int(i), "class_id": cid, "label": LABELS_FR.get(cid, cid),
                "family": FAMILLE_DE.get(cid, "Autre"), "probability": round(float(proba[i]), 4),
                "test_recall": fiab.get("recall"), "test_precision": fiab.get("precision"),
            })

        alertes = []
        for cid, nature in CLASSES_VIGILANCE.items():
            if cid in self.classes:
                j = self.classes.index(cid)
                if proba[j] >= SEUIL_VIGILANCE and j in ordre[:3]:
                    alertes.append({"level": "high",
                                    "message": f"Lésion potentiellement {nature} ({LABELS_FR[cid]}) dans le top 3 "
                                               f"({proba[j]:.0%}) : examen dermatologique recommandé."})
        conf = niveau_confiance(p1, p1 - p2)
        if conf == "faible":
            alertes.append({"level": "medium", "message": "Confiance faible : plusieurs diagnostics restent plausibles."})
        if self.classes[int(ordre[0])] == "Unknown_Normal":
            alertes.append({"level": "info",
                            "message": "Le modèle ne reconnaît pas de maladie parmi les 22 classes apprises."})
        if self.demo:
            alertes.insert(0, {"level": "high", "message": "MODE DÉMO : résultats fictifs. Placez le fichier du "
                                                           "modèle dans le dossier « model » puis relancez."})
        return {
            "model": self.info(),
            "prediction": {
                "top3": top3,
                "all": [{"class_id": c, "label": LABELS_FR.get(c, c), "family": FAMILLE_DE.get(c, "Autre"),
                         "probability": round(float(p), 4)}
                        for c, p in sorted(zip(self.classes, proba), key=lambda t: -t[1])],
                "confidence_level": conf,
                "margin_top1_top2": round(p1 - p2, 4),
            },
            "warnings": alertes,
            "disclaimer": DISCLAIMER,
        }

    # -- 2) Explicabilité par occlusion (plus lente : n x n prédictions)
    def expliquer(self, image: np.ndarray, class_index: int, grille: int = 8) -> dict:
        from PIL import Image
        grille = int(grille) if int(grille) in (4, 8, 16) else 8
        patch = IMG_SIZE // grille
        p_ref = float(self.probabilites(image[None])[0, class_index])
        fond = image.mean(axis=(0, 1))
        lot = np.repeat(image[None], grille * grille, axis=0)
        for k in range(grille * grille):
            i, j = divmod(k, grille)
            lot[k, i * patch:(i + 1) * patch, j * patch:(j + 1) * patch] = fond
        p = self.probabilites(lot)[:, class_index]
        baisse = (p_ref - p).reshape(grille, grille)
        imp = np.clip(baisse, 0, None)
        if imp.max() > 0:
            imp = imp / imp.max()

        carte = np.asarray(Image.fromarray((imp * 255).astype(np.uint8)).resize(
            (IMG_SIZE, IMG_SIZE), Image.BICUBIC), dtype=np.float32) / 255
        chaleur = colormap_jet(carte)
        superpose = (0.55 * image + 0.45 * chaleur).clip(0, 255)
        zones = sorted(({"row": int(i), "col": int(j), "importance": round(float(imp[i, j]), 3),
                         "prob_drop": round(float(baisse[i, j]), 4)}
                        for i in range(grille) for j in range(grille)), key=lambda z: -z["importance"])[:5]
        c = grille // 4
        part_centre = float(imp[c:grille - c, c:grille - c].sum() / max(imp.sum(), 1e-9))
        cid = self.classes[class_index]
        return {
            "method": "occlusion", "class_id": cid, "label": LABELS_FR.get(cid, cid),
            "reference_probability": round(p_ref, 4), "grid_size": grille, "patch_size": patch,
            "grid": np.round(imp, 3).tolist(), "prob_drop": np.round(baisse, 4).tolist(),
            "heatmap_png": png_base64(chaleur), "overlay_png": png_base64(superpose),
            "top_regions": zones,
            "center_share": round(part_centre, 3),
            "text": (f"L'image est découpée en {grille} x {grille} carrés de {patch} px. Chaque carré est masqué "
                     f"à tour de rôle : plus la probabilité de « {LABELS_FR.get(cid, cid)} » baisse quand on le "
                     f"masque, plus la zone est rouge. {round(100 * part_centre)} % de l'importance se trouve "
                     f"dans la moitié centrale de l'image."),
        }


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def charger(dossier_modele: str, demo: bool = False):
    d = Path(dossier_modele)
    classes = json.loads((d / "class_names.json").read_text(encoding="utf-8"))
    card_path = d / "model_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else None

    if demo:
        return Predicteur(ModeleDemo(len(classes)), classes, card, demo=True), None

    chemin = trouver_modele(d)
    if isinstance(chemin, str):          # message d'erreur
        return None, chemin

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    print(f"Chargement du modèle {chemin.name} ... (30 s à 2 min)")
    if chemin.suffix == ".tflite":
        model = ModeleTFLite(chemin, mode=mode_pretraitement(d))
    else:
        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        import keras
        try:
            import keras_hub  # noqa: F401  (nécessaire pour le ViT keras-hub)
        except ImportError:
            pass
        model = keras.saving.load_model(chemin, compile=False)
    pred = Predicteur(model, classes, card)
    pred.probabilites(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32))  # pré-chauffage + vérification
    print(f"Modèle prêt : {chemin.name}")
    return pred, None


def trouver_modele(d: Path):
    """MODEL_FILE si défini, sinon un .keras, sinon un .tflite (non quantifié de préférence)."""
    fichier = os.environ.get("MODEL_FILE")
    if fichier:
        chemin = d / fichier
        return chemin if chemin.exists() else f"Fichier introuvable : {chemin.resolve()}"
    keras_ = sorted(d.glob("*.keras"))
    if keras_:
        return keras_[0]
    tfl = sorted(d.glob("*.tflite"), key=lambda p: ("quant" in p.name.lower(), p.name))
    if tfl:
        return tfl[0]
    return (f"Aucun modèle (.keras ou .tflite) trouvé dans « {d.resolve()} ». "
            f"Copiez-y vit_model.tflite (ou vit_finetuned.keras) puis relancez.")


def mode_pretraitement(d: Path) -> str:
    """Lit model/preprocessing.json (créé par tools/verifier_tflite.py) ; « vit » par défaut."""
    f = d / "preprocessing.json"
    if f.exists():
        mode = json.loads(f.read_text(encoding="utf-8")).get("mode", "vit")
        if mode in MODES_PRETRAITEMENT:
            return mode
    return os.environ.get("TFLITE_PREPROCESSING", "vit")
