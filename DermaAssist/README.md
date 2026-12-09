# DermaAssist — aide au diagnostic des maladies de la peau (local)

Interface web qui utilise le modèle **ViT fine-tuné** (accuracy 71,7 %, top 3 89,1 %, F1 macro 0,690) sur **votre ordinateur**, sans hébergement.
Le médecin envoie une photo, l'outil propose le **top 3 avec pourcentages**, montre une **carte d'explicabilité** (occlusion), puis **le médecin valide ou corrige** le diagnostic.

> Outil pédagogique, non validé cliniquement. L'IA propose, le médecin décide.

## Structure du projet

```
DermaAssist/
├── model/                    ← LE MODÈLE VA ICI
│   ├── vit_model.tflite      ← votre modèle TFLite (≈ 340 Mo)  — OU vit_finetuned.keras
│   ├── preprocessing.json    ← créé par tools/verifier_tflite.py (prétraitement du TFLite)
│   ├── class_names.json      ← les 22 classes, dans l'ordre de l'entraînement (fourni)
│   └── model_card.json       ← scores du modèle affichés dans l'interface (fourni)
├── app/
│   ├── server.py             ← serveur local (FastAPI) : API + interface
│   └── inference.py          ← prétraitement, top 3, explicabilité
├── web/                      ← interface (HTML / CSS / JavaScript)
├── tools/verifier_tflite.py  ← vérifie / choisit le prétraitement du modèle TFLite
├── requirements.txt
├── lancer.bat                ← Windows : double-clic
└── lancer.sh                 ← Mac / Linux
```

## 1. Où mettre le modèle

1. Ouvrez le zip téléchargé depuis Colab.
2. Copiez **`vit_model.tflite`** (ou `vit_model_quant.tflite`, ou `vit_finetuned.keras`) dans le dossier **`model/`**.
   Ordre de priorité si plusieurs fichiers : `.keras`, puis `.tflite` non quantifié, puis `.tflite` quantifié.
3. `class_names.json` est déjà fourni (ordre alphabétique = ordre de `image_dataset_from_directory`). Si vous avez celui exporté par Colab, remplacez-le par le vôtre : **l'ordre doit être exactement celui de l'entraînement**, sinon les noms des maladies seront faux.

Pour forcer un fichier précis : variable d'environnement `MODEL_FILE=vit_model_quant.tflite`.

### Cas d'un modèle `.tflite` : vérifier le prétraitement (une seule fois)

Le `.tflite` exporté depuis keras-hub **ne contient pas le prétraitement** du ViT. Le serveur le refait :
l'image 128 × 128 est agrandie à la taille d'entrée du modèle (224 × 224) puis normalisée dans [-1, 1].
Pour **vérifier** que c'est la bonne normalisation, lancez une fois :

```bash
python tools/verifier_tflite.py --images "C:/chemin/vers/SkinDisease/test"
# ou, sans le dataset sur le PC :  pip install kagglehub  puis  python tools/verifier_tflite.py --kaggle
```

Le script teste 4 normalisations sur 110 images du test, affiche l'accuracy de chacune, et enregistre la meilleure dans
`model/preprocessing.json`. Avec le bon réglage, l'accuracy doit être **proche de 70 %**. Si toutes sont basses,
`class_names.json` n'est pas dans le bon ordre ou le fichier n'est pas le ViT fine-tuné. Relancez ensuite le serveur.

| | `.tflite` (343 Mo) | `.tflite` quantifié (88 Mo) | `.keras` (1 Go) |
|---|---|---|---|
| Précision | identique au Keras | très légèrement inférieure | référence |
| Vitesse | rapide | la plus rapide | plus lent à charger |
| Dépend des versions Colab | non | non | oui (section 3) |

## 2. Installer et lancer

**Prérequis :** Python **3.10, 3.11 ou 3.12** ([python.org](https://www.python.org/downloads/), cochez « Add Python to PATH »).

**Windows :** double-cliquez sur **`lancer.bat`**.
**Mac / Linux :** `./lancer.sh`

Au premier lancement, le script crée un environnement Python et installe TensorFlow (quelques minutes). Ensuite le navigateur s'ouvre sur **http://localhost:8000**. Le chargement du modèle prend 30 s à 2 min (l'indicateur en haut à droite passe à « Modèle prêt »).

Lancement manuel :
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux : source .venv/bin/activate)
pip install -r requirements.txt
python app/server.py
```

**Tester l'interface sans le modèle :** `python app/server.py --demo` (ou `lancer.bat --demo`) — résultats fictifs, clairement signalés.

## 3. Versions (modèle .keras uniquement)

Un fichier `.keras` doit être chargé avec des versions proches de celles qui l'ont créé. Dans Colab, exécutez :
```python
import tensorflow as tf, keras, keras_hub
print(tf.__version__, keras.__version__, keras_hub.__version__)
```
puis installez les mêmes versions sur votre PC, par exemple :
```bash
pip install tensorflow==2.19.0 keras==3.10.0 keras-hub==0.21.1
```

## 4. Utilisation

| Page | Contenu |
|---|---|
| **Accueil** | état du modèle, chiffres clés, principe « l'IA propose, le médecin décide » |
| **Nouvelle analyse** | dossier pseudonymisé, symptômes, photo (fichier, glisser-déposer ou appareil photo sur mobile), contrôle de qualité de la photo |
| **Résultat** | top 3 + pourcentages, fiabilité du modèle pour chaque maladie, niveau de confiance, alertes (cancer / lésion précancéreuse), 22 probabilités |
| **Explicabilité** | carte d'occlusion 4×4, 8×8 ou 16×16, pour chacune des 3 propositions : image / carte / superposition, opacité, grille survolable, zones les plus décisives |
| **Décision du médecin** | confirmer une proposition, choisir une autre maladie ou un diagnostic hors liste, conduite à tenir, certitude, commentaire |
| **Rapport** | page imprimable / PDF (filigrane « NON VALIDÉ » tant que le médecin n'a pas décidé) |
| **Historique** | recherche, filtres, taux d'accord médecin / IA, export CSV / JSON, import JSON |
| **Le modèle** | comparaison des modèles du projet, rappel / précision des 22 maladies, limites |

**Confidentialité :** les dossiers sont enregistrés uniquement dans le navigateur (localStorage). La photo est envoyée au serveur **local** (votre PC) et n'est jamais écrite sur le disque.

## 5. Comment ça marche

1. La photo est redimensionnée en **128 × 128 RGB**, exactement comme pendant l'entraînement.
2. Le ViT renvoie 22 scores (logits) → **softmax** → probabilités → top 3.
3. **Occlusion** : chaque carré de l'image est masqué à tour de rôle (couleur moyenne) ; la baisse de probabilité de la maladie mesure l'importance du carré → carte de chaleur.

API (documentation interactive sur http://localhost:8000/docs) :
`GET /api/status`, `GET /api/classes`, `GET /api/model-card`, `POST /api/predict` (photo), `GET /api/explain/{id}?class_index=&grid=`.

## 6. Problèmes fréquents

| Problème | Solution |
|---|---|
| « Aucun modèle (.keras ou .tflite) trouvé » | le fichier n'est pas dans `model/` |
| TFLite : propositions incohérentes | lancer `tools/verifier_tflite.py` (section 1) |
| Erreur au chargement du modèle | aligner les versions (section 3) |
| « Le modèle sort N classes, mais class_names.json en contient 22 » | mauvais `class_names.json` ou mauvais modèle |
| Explicabilité lente | choisir la précision « Rapide (4×4) » ; la carte 16×16 demande 257 prédictions |
| Port 8000 déjà utilisé | `python app/server.py --port 8080` |
| « Analyse expirée » après redémarrage | bouton « Réanalyser la photo enregistrée » |
