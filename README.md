# 🖼️ CBIR Shape · Recherche d’images par la forme

**Retrouvez les silhouettes les plus proches d’une image en comparant leur contour, leur squelette ou les deux.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

CBIR Shape applique la recherche d’images par le contenu (*Content-Based Image Retrieval*, ou CBIR) à la collection `Formes/`. Le projet combine dix descripteurs visuels, trois distances et un retour de pertinence inspiré de Rocchio pour affiner le classement selon vos votes.

## Sommaire

- [Démarrage rapide](#démarrage-rapide)
- [Fonctionnalités](#fonctionnalités)
- [Architecture du projet](#architecture-du-projet)
- [Descripteurs visuels](#descripteurs-visuels)
- [Recherche par similarité](#recherche-par-similarité)
- [Évaluation](#évaluation)
- [Structure du projet](#structure-du-projet)

## Démarrage rapide

### Interface web

Depuis la racine du projet, installez les dépendances et lancez Streamlit.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Ouvrez l’adresse indiquée dans le terminal. Dans **Recherche**, sélectionnez `bat-2.jpg` dans la base ou importez votre propre image, puis choisissez le vecteur, la distance et le nombre de résultats.

### Terminal

```powershell
python main.py recherche bat-2.jpg --vecteur squelette --distance manhattan --top 5
python main.py recherche apple-1.jpg --vecteur concat --distance euclidienne
python main.py evaluer --top 5
python main.py evaluer --top 5 --distance manhattan
```

La commande `recherche` accepte un nom de fichier dans `Formes/` ou un chemin vers une image. L’option `--vecteur` accepte `forme`, `squelette`, `concat` ou un descripteur, par exemple `fourier`. Sans `--distance`, la recherche utilise la distance euclidienne et l’évaluation teste les trois distances.

## Fonctionnalités

| Vue Streamlit | Ce que vous pouvez faire |
|---|---|
| **Recherche** | Visualiser l’image de départ, sa silhouette, son contour et son squelette. Classer les images similaires et voter sur leur pertinence. |
| **Comparaison** | Comparer côte à côte les résultats des vecteurs `forme`, `squelette` et `concat` pour la même requête. |
| **Évaluation** | Explorer les métriques globales, les courbes précision-rappel et la mAP par classe. |

## Architecture du projet

Chaque flèche part du fichier qui utilise un module ou une donnée. Les flèches en pointillé correspondent aux aperçus dessinés dans l’interface web.

```mermaid
flowchart LR
    subgraph interfaces[Interfaces]
        web["app.py<br/>Interface web Streamlit"]
        cli["main.py<br/>Interface terminal"]
    end

    subgraph recherche[Traitement et recherche]
        classement["retrieval.py<br/>Index, distances et classement"]
        pretraitement["preprocessing.py<br/>Silhouette binaire"]
        forme["shape_descriptors.py<br/>Descripteurs de forme et de contour"]
        squelette["skeletonization.py<br/>Squelette et ses descripteurs"]
    end

    evaluation["evaluation.py<br/>Métriques de recherche"]
    avis["feedback_store.py<br/>Gestion des votes"]
    images["Formes/<br/>Base d’images"]
    votes[("feedback.sqlite3<br/>Votes enregistrés")]

    web --> classement
    cli --> classement
    web --> evaluation
    cli --> evaluation
    evaluation -->|index et distances| classement
    web -->|image requête| pretraitement
    cli -->|image requête| pretraitement
    classement -->|images à indexer| pretraitement
    classement --> forme
    classement --> squelette
    pretraitement -->|lecture des images| images
    web -.->|aperçu du contour| forme
    web -.->|aperçu du squelette| squelette
    web -->|lecture et enregistrement des avis| avis
    avis --> votes

    classDef interface fill:#DDF4EB,stroke:#0F766E,color:#102721;
    classDef module fill:#F4F8F7,stroke:#59877A,color:#172925;
    classDef stockage fill:#E8EFFA,stroke:#466895,color:#18293F;
    class web,cli interface;
    class classement,pretraitement,forme,squelette,evaluation,avis module;
    class images,votes stockage;
```

## Descripteurs visuels

Chaque image est convertie en silhouette binaire par seuillage d’Otsu, puis nettoyée, recadrée et redimensionnée. Le squelette est extrait par amincissement de Zhang-Suen et élagage des petites branches.

| Famille | Descripteur | Ce qu’il mesure | Dimension |
|---|---|---|---:|
| Forme | `hu` | Moments de Hu de la silhouette | 7 |
| Forme | `fourier` | Composantes de Fourier du profil radial du contour | 16 |
| Forme | `geom` | Géométrie globale, dont la circularité et l’allongement | 7 |
| Forme | `cdist` | Distribution des distances du contour au centroïde | 16 |
| Forme | `curv` | Distribution de la courbure locale du contour | 12 |
| Squelette | `sk_topo` | Extrémités, jonctions, branches et longueurs | 7 |
| Squelette | `sk_radial` | Distribution des distances du squelette au centroïde | 12 |
| Squelette | `sk_width` | Épaisseur locale le long du squelette | 10 |
| Squelette | `sk_ends` | Distribution des distances des extrémités au centroïde | 8 |
| Squelette | `sk_hu` | Moments de Hu du squelette dilaté | 7 |

Les cinq descripteurs de forme donnent un vecteur de **58 valeurs**, ceux du squelette en donnent **44**, et `concat` réunit les **102 valeurs**.

## Recherche par similarité

1. **Indexation**. Les images de `Formes/` sont prétraitées et leurs descripteurs sont calculés à la construction de l’index.
2. **Normalisation**. Chaque composante est centrée et réduite à partir des statistiques de la base, puis limitée à ±5. Chaque bloc est pondéré par `1/√d`, où `d` est sa dimension, pour limiter l’influence de sa taille sur la distance.
3. **Classement**. L’image requête suit le même traitement. Les résultats sont triés par distance croissante (euclidienne, Manhattan ou cosinus). Si la requête vient de la base, elle est exclue des résultats.

### Retour de pertinence

Dans la vue **Recherche**, les boutons 👍 et 👎 enregistrent votre avis pour chaque résultat dans `feedback.sqlite3`. Un second clic sur le même bouton retire le vote.

Après chaque vote, une variante de Rocchio rapproche le vecteur initial de la requête de la moyenne des images jugées pertinentes et l’éloigne de celle des images écartées. Les résultats validés passent en tête. Les résultats écartés sont regroupés sous **Autres images évaluées**.

## Évaluation

Les images de `Formes/` suivent le format `classe-numéro.jpg`. Par exemple, `bat-2.jpg` appartient à la classe `bat`. L’évaluation utilise ces classes pour juger la pertinence des résultats.

Chaque image d’une classe comptant au moins deux exemples sert de requête à tour de rôle selon le protocole *leave-one-out*. Les métriques principales excluent l’image requête. Le score Bull’s eye la compte dans sa fenêtre de `2n` résultats, où `n` est la taille de la classe.

| Mesure | Ce qu’elle indique |
|---|---|
| Top-1 | Part des requêtes dont le premier résultat appartient à la bonne classe |
| Précision@k | Part des `k` premiers résultats qui appartiennent à la bonne classe |
| Rappel@k | Part des autres images de la bonne classe retrouvées parmi les `k` premiers résultats |
| mAP | Moyenne des précisions moyennes calculées sur le classement complet |
| Bull’s eye | Fraction des images de la bonne classe retrouvées dans les `2n` premières positions |

Le rapport détaille les méthodes et analyse les résultats. [Consulter le rapport CBIR (PDF)](rapport_CBIR.pdf)

## Structure du projet

| Fichier | Rôle |
|---|---|
| `app.py` | Lance l’interface web Streamlit pour chercher des images, consulter les résultats et voter. |
| `main.py` | Permet de lancer une recherche ou une évaluation depuis le terminal. |
| `preprocessing.py` | Transforme l’image en silhouette noir et blanc (méthode d’Otsu), puis la nettoie, la recadre et la redimensionne. |
| `shape_descriptors.py` | Calcule cinq descripteurs numériques de la forme et de son contour (`hu`, `fourier`, `geom`, `cdist`, `curv`). |
| `skeletonization.py` | Extrait le squelette de la silhouette avec Zhang-Suen et élagage, puis calcule cinq descripteurs (`sk_topo`, `sk_radial`, `sk_width`, `sk_ends`, `sk_hu`). |
| `retrieval.py` | Construit l’index des images, normalise leurs descripteurs et classe les résultats par similarité avec l’image recherchée. |
| `evaluation.py` | Teste chaque image de la base à tour de rôle et mesure la qualité des résultats (Top-1, précision@k, rappel@k, mAP, Bull’s eye et courbe rappel-précision). |
| `feedback_store.py` | Lit, enregistre et retire les votes associés à chaque requête et résultat. |
| `feedback.sqlite3` | Contient les votes enregistrés. Cette base locale est créée au premier vote. |
| `Formes/` | Contient les images à indexer, qui peuvent aussi servir d’images de départ pour une recherche. |
| `.streamlit/config.toml` | Configure le serveur local et les couleurs de l’interface. |
| `requirements.txt` | Liste les bibliothèques Python nécessaires. |
| `README.md` | Explique comment installer et utiliser le projet. |
| `rapport_CBIR.pdf` | Présente les méthodes de traitement, les mesures d’évaluation et l’analyse des résultats. |
| `.gitignore` | Indique à Git quels fichiers ignorer, comme la base de votes locale. |
| `.gitattributes` | Indique à Git de traiter les images et les PDF comme des fichiers binaires. |
