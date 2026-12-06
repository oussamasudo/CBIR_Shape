# CBIR Shape

Recherche d'images par le contenu, uniquement à partir de la **forme** : 5 descripteurs de contour,
5 descripteurs de squelette, recherche par distance au choix et évaluation des performances.

## Installation

```powershell
python -m pip install -r requirements.txt
```

Les images binaires sont dans `Formes/` (nom = `classe-numéro.jpg`, ex. `bat-2.jpg`).

## Architecture du projet

Chaque flèche part du fichier qui utilise un module ou une donnée. Les flèches en pointillé correspondent aux aperçus dessinés dans l’interface web.

```mermaid
flowchart TB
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

Lors de l’indexation, `retrieval.py` fait prétraiter chaque image de `Formes/` puis récupère ses deux familles de descripteurs. Une recherche suit les mêmes étapes pour l’image requête et utilise la distance sélectionnée pour la comparer à l’index.

Dans l’interface web, un vote est envoyé à `feedback_store.py`. Au moment de recalculer les résultats, `app.py` récupère les avis de cette requête et les transmet à `retrieval.py` pour ajuster le classement.

## Structure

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

## Terminal

```powershell
python main.py recherche bat-2.jpg --vecteur squelette --distance manhattan --top 5
python main.py recherche apple-1.jpg --vecteur concat --distance euclidienne
python main.py evaluer --top 5                      # trois distances
python main.py evaluer --top 5 --distance manhattan
```

- `--vecteur` : `forme`, `squelette`, `concat`, ou un descripteur seul (`hu`, `fourier`, `sk_width`...).
- `--distance` : `euclidienne`, `manhattan`, `cosinus`.
- La requête peut être un nom dans `Formes/` ou un chemin d'image ; si elle appartient à la base, elle est exclue du classement.

## Interface web

```powershell
python -m streamlit run app.py
```

Le menu dans la barre latérale gauche donne accès à trois vues. **Recherche** affiche la requête, la silhouette, le contour,
le squelette et les résultats. **Comparaison** montre les résultats pour les trois vecteurs avec la même requête.
**Évaluation** affiche les métriques, les courbes et la mAP par classe.

Dans **Recherche**, les boutons sous chaque résultat permettent de signaler si l’image est pertinente pour la requête.
Les avis sont enregistrés automatiquement dans `feedback.sqlite3`. Un deuxième clic sur le même pouce retire le vote.
Le classement se met à jour après chaque vote. Une variante de Rocchio rapproche le vecteur de la requête de la
moyenne des images jugées pertinentes et l’éloigne de celle des images jugées non pertinentes. Les images validées
passent en tête et les images écartées restent accessibles dans **Autres images évaluées**.

## Normalisation

Chaque composante est centrée-réduite (statistiques de la base), écrêtée à ±5 et pondérée par 1/√dim de son descripteur,
pour que chaque descripteur pèse autant dans une concaténation. L'index doit être recalculé si la base change
(automatique au lancement).
