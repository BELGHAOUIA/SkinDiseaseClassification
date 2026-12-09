"""
DermaAssist — serveur local
Lancement :  python app/server.py           (avec le vrai modèle dans le dossier model/)
             python app/server.py --demo    (sans modèle, résultats fictifs pour tester l'interface)
Puis ouvrir http://localhost:8000
"""
import argparse
import sys
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, File, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import inference  # noqa: E402

MAX_MO = 15
ETAT = {"pred": None, "erreur": None, "chargement": True}
IMAGES = OrderedDict()          # analyses récentes en mémoire (pour l'explicabilité)
VERROU = threading.Lock()       # une inférence à la fois (TensorFlow sur CPU)


def creer_app(dossier_modele: Path, demo: bool) -> FastAPI:
    app = FastAPI(title="DermaAssist API", version="1.0", description=inference.DISCLAIMER)

    def charger():
        try:
            ETAT["pred"], ETAT["erreur"] = inference.charger(str(dossier_modele), demo=demo)
        except Exception as e:  # versions incompatibles, fichier corrompu...
            ETAT["erreur"] = f"Le modèle n'a pas pu être chargé : {type(e).__name__} : {e}"
            print("ERREUR :", ETAT["erreur"])
        ETAT["chargement"] = False

    threading.Thread(target=charger, daemon=True).start()

    def predicteur():
        if ETAT["chargement"]:
            raise HTTPException(503, "Le modèle est en cours de chargement, réessayez dans quelques secondes.")
        if ETAT["pred"] is None:
            raise HTTPException(503, ETAT["erreur"] or "Modèle indisponible.")
        return ETAT["pred"]

    @app.get("/api/status")
    def status():
        p = ETAT["pred"]
        return {"loading": ETAT["chargement"], "ready": p is not None, "error": ETAT["erreur"],
                "model": p.info() if p else None, "disclaimer": inference.DISCLAIMER}

    @app.get("/api/classes")
    def classes():
        p = predicteur()
        return [{"index": i, "class_id": c, "label": inference.LABELS_FR.get(c, c),
                 "family": inference.FAMILLE_DE.get(c, "Autre"),
                 **{k: v for k, v in p.par_classe.get(c, {}).items() if k != "class_id"}}
                for i, c in enumerate(p.classes)]

    @app.get("/api/model-card")
    def model_card():
        p = predicteur()
        return {**p.card, "info": p.info()}

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...)):
        p = predicteur()
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(415, "Le fichier doit être une image (JPEG, PNG...).")
        data = await file.read()
        if len(data) > MAX_MO * 1024 * 1024:
            raise HTTPException(413, f"Image trop lourde (maximum {MAX_MO} Mo).")
        try:
            image = inference.charger_image(data)
        except Exception:
            raise HTTPException(400, "Image illisible : utilisez un fichier JPEG ou PNG.")
        t = time.time()
        with VERROU:
            res = p.predire(image)
        aid = uuid.uuid4().hex[:12]
        IMAGES[aid] = image
        while len(IMAGES) > 30:
            IMAGES.popitem(last=False)
        res.update({"analysis_id": aid, "image_png": inference.png_base64(image),
                    "duration_s": round(time.time() - t, 2)})
        return res

    @app.get("/api/explain/{aid}")
    def explain(aid: str, class_index: int = Query(...), grid: int = Query(8)):
        p = predicteur()
        if aid not in IMAGES:
            raise HTTPException(404, "Analyse expirée (serveur redémarré) : relancez l'analyse de l'image.")
        if not 0 <= class_index < len(p.classes):
            raise HTTPException(400, "Classe inconnue.")
        t = time.time()
        with VERROU:
            res = p.expliquer(IMAGES[aid], class_index, grid)
        res["duration_s"] = round(time.time() - t, 2)
        return res

    web = RACINE / "web"
    app.mount("/static", StaticFiles(directory=web), name="static")

    @app.get("/")
    def accueil():
        return FileResponse(web / "index.html")

    return app


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description="DermaAssist — serveur local")
    ap.add_argument("--demo", action="store_true", help="résultats fictifs, sans modèle")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-dir", default=str(RACINE / "model"))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    url = f"http://localhost:{a.port}"
    print("=" * 60)
    print(" DermaAssist", "(MODE DÉMO)" if a.demo else "")
    print(f" Interface : {url}")
    print(" Arrêter : Ctrl + C")
    print("=" * 60)
    if not a.no_browser:
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(creer_app(Path(a.model_dir), a.demo), host="127.0.0.1", port=a.port, log_level="warning")
