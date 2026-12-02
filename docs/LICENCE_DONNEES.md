# Note sur les données et leur licence

## Ce que contient ce dépôt

Le dépôt contient du **code**, des **figures d'évaluation** et des **métriques**. Il ne
contient pas le dataset d'entraînement.

| Élément | Distribué | Statut |
| --- | --- | --- |
| Code source (`scripts/`, `configs/`) | Oui | MIT — voir [`LICENSE`](../LICENSE) |
| Figures d'évaluation (`docs/figures/`) | Oui | Graphiques statistiques, aucun pixel des images source |
| `results.csv` | Oui | Métriques brutes issues de l'entraînement |
| 1 330 images d'entraînement | **Non** | Droits de tiers — voir ci-dessous |
| Poids du modèle (`best.pt`, 6 Mo) | **Non** | Régénérable par `scripts/train.py` |

## Provenance des images

Les images du dataset proviennent de banques d'images publiques et ont été utilisées à des
fins de recherche. Plusieurs portent des filigranes de fournisseurs commerciaux
(« alamy », « dreamstime »).

**Elles ne sont donc pas redistribuées.** Ce choix est délibéré et non un oubli :

- leurs conditions d'utilisation interdisent la redistribution, et autorisent au mieux
  un usage de recherche ;
- les publier exposerait ce dépôt à une demande de retrait ;
- les fichiers sont exclus par le `.gitignore` (`data/`, `datasets/`, `*.zip`).

## Ce que cela implique pour la reproduction

Le pipeline est reproductible de bout en bout **si vous disposez du dataset** :

```bash
python scripts/xml_to_yolo.py --src ./data/raw_dataset --dst ./datasets/ppe
python scripts/train.py --gpu --epochs 100 --imgsz 640 --batch 16 --name ppe_v1
python scripts/evaluate.py --weights best.pt --split test
```

Les résultats publiés ici (mAP50 0.881, mAP50-95 0.497) ne peuvent pas être vérifiés sans
les images. En revanche, `docs/figures/results.csv` contient les métriques époque par
époque, et `docs/RESULTATS.md` détaille la méthode — les chiffres sont donc auditables
même sans accès aux données.

## Zone grise : le modèle entraîné

Un modèle entraîné sur des images sous licence est un cas juridiquement mal tranché. La
plupart des fournisseurs de banques d'images interdisent l'**usage commercial des images**,
et ne se prononcent pas explicitement sur l'**entraînement**. Deux positions coexistent :

- l'entraînement produit un artefact statistique qui ne contient pas les images ;
- l'exploitation commerciale du modèle dérive de l'usage des images.

C'est pourquoi les poids ne sont pas distribués. Un modèle entraîné dans un cadre de
recherche ou de formation se situe dans une zone que la jurisprudence n'a pas tranchée.

## Réutilisation

| Usage | Autorisation |
| --- | --- |
| Lire le code, l'exécuter, le modifier | Oui — licence MIT |
| Réutiliser les scripts sur vos propres données | Oui |
| Reproduire la méthode, citer ce dépôt | Oui |
| Redistribuer les images | Non — droits de tiers |
| Usage commercial d'un modèle entraîné sur ces images | À vérifier auprès des fournisseurs |

## Crédits

Si vous citez ce travail :

> EL MAMMERI, Nasreddine. *Construction Site PPE Detection — YOLOv8*.
> Détection de 6 classes d'EPI sur images de chantier, mAP50 0.881.
> GitHub : https://github.com/Nasreddine-EL-MAMMERI/ppe-detection-yolo
