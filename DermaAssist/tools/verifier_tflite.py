"""
Vérifie le prétraitement du modèle TFLite sur de vraies images du test, et choisit le bon.

Le fichier .tflite exporté depuis keras-hub ne contient pas le prétraitement (redimensionnement +
normalisation). Ce script essaie les 4 normalisations possibles sur des images dont on connaît la classe,
garde celle qui donne la meilleure accuracy et l'enregistre dans model/preprocessing.json.

Utilisation :
    python tools/verifier_tflite.py --images "C:/chemin/SkinDisease/test"
    python tools/verifier_tflite.py --kaggle          (télécharge le dataset avec kagglehub)

Le dossier --images doit contenir un sous-dossier par classe (comme SkinDisease/test).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "app"))
import inference  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="dossier test/ avec un sous-dossier par classe")
    ap.add_argument("--kaggle", action="store_true", help="télécharger le dataset avec kagglehub")
    ap.add_argument("--par-classe", type=int, default=5, help="images testées par classe (défaut 5)")
    ap.add_argument("--model-dir", default=str(RACINE / "model"))
    a = ap.parse_args()

    d = Path(a.model_dir)
    classes = json.loads((d / "class_names.json").read_text(encoding="utf-8"))
    chemin = inference.trouver_modele(d)
    if isinstance(chemin, str) or chemin.suffix != ".tflite":
        sys.exit(f"Aucun fichier .tflite utilisable dans {d} ({chemin})")

    if a.kaggle:
        import kagglehub
        base = Path(kagglehub.dataset_download("pacificrm/skindiseasedataset"))
        dossier = next(p for p in base.rglob("test") if p.is_dir())
    elif a.images:
        dossier = Path(a.images)
    else:
        sys.exit("Indiquez --images <dossier test> ou --kaggle")

    random.seed(0)
    echantillon = []
    for i, c in enumerate(classes):
        sous = dossier / c
        if not sous.is_dir():
            sys.exit(f"Sous-dossier manquant : {sous} (les noms doivent correspondre à class_names.json)")
        fichiers = sorted(p for p in sous.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        echantillon += [(p, i) for p in random.sample(fichiers, min(a.par_classe, len(fichiers)))]
    X = np.stack([inference.charger_image(p.read_bytes()) for p, _ in echantillon])
    y = np.array([i for _, i in echantillon])
    print(f"\n{len(y)} images de {dossier} | modèle {chemin.name}\n")

    resultats = {}
    for mode, desc in inference.MODES_PRETRAITEMENT.items():
        t = time.time()
        m = inference.ModeleTFLite(chemin, mode=mode)
        proba = inference.vers_probabilites(m.predict(X, batch_size=16))
        acc = float((proba.argmax(1) == y).mean())
        top3 = float(np.mean([yy in np.argsort(-p)[:3] for yy, p in zip(y, proba)]))
        resultats[mode] = acc
        print(f"  {mode:<9} accuracy {acc:6.1%}  top-3 {top3:6.1%}  ({time.time() - t:4.0f} s)  — {desc}\n")

    meilleur = max(resultats, key=resultats.get)
    (d / "preprocessing.json").write_text(json.dumps({"mode": meilleur, "accuracy_verification": resultats},
                                                     indent=2), encoding="utf-8")
    print(f"=> Prétraitement retenu : « {meilleur} » ({resultats[meilleur]:.1%}), enregistré dans {d / 'preprocessing.json'}")
    if resultats[meilleur] < 0.5:
        print("ATTENTION : accuracy faible pour tous les modes. Vérifiez class_names.json (ordre des classes) "
              "et que le .tflite est bien le ViT fine-tuné.")
    else:
        print("Attendu pour le ViT fine-tuné : environ 70 % (71,7 % sur tout le test). Relancez le serveur.")


if __name__ == "__main__":
    main()
