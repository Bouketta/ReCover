# ReCover — code final

ReCover ajoute à un détecteur gelé (Dinomaly, RD4AD) une mémoire des patchs normaux qu'il reconstruit le moins bien,
et baisse le score des patchs qui leur ressemblent : `s = min(R, τ·d/r)`.

## Lancer

```bash
cd ~/recover_code && source .venv/bin/activate
bash final.sh                 # tout : évaluation (ce qui est déjà fait est sauté), coût matériel, tableaux, figures
bash more.sh                  # compléments : P-AP/P-F1max, figure du mécanisme, rayon propre
```

Résultat : `results/paper/RESULTS.md` (à lire en premier), `results/paper/tables.tex` (à coller dans le papier),
`results/paper/fig_*.pdf`. Le journal est dans `work/logs/final.log`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `config.yaml` | chemins des données et réglages communs (le seul fichier à modifier) |
| `data.py` | jeux de données et splits TRAIN / CAL / TEST (figés dans `work/splits`) |
| `networks.py`, `train.py` | Dinomaly (modèle officiel) et son entraînement |
| `rd4ad.py` | RD4AD : modèle et entraînement (`python rd4ad.py --dataset mvtec`) |
| `detectors.py` | interface commune : features `z` et erreurs `R` par patch |
| `recover_core.py` | **la méthode** : τ, F, r, couverture gloutonne, score corrigé |
| `metrics.py`, `evaluator.py` | carte d'anomalie, score image, métriques |
| `evaluate.py` | évaluation complète d'un détecteur sur un dataset (tableau principal, ablation, sensibilité) |
| `bench.py` | coût d'inférence : latence, débit, mémoire GPU, énergie |
| `report.py` | tableaux, intervalles de confiance, figures du papier |
| `final.sh` | enchaîne tout |
| `more.sh` | expériences complémentaires (proches du protocole de Dinomaly) |
| `clean_project.py` | range le projet (archive tout le reste dans `_archive_<date>/`) |

## Dossiers

```
work/models/            mvtec.pth, visa.pth, openad.pth (Dinomaly) ; rd4ad/<dataset>_<catégorie>.pth
work/splits/            un fichier par catégorie (ne jamais supprimer : il fixe TRAIN / CAL)
work/final_memories/    mémoires ReCover, τ, r, seuils (utilisées par bench.py)
results/final/          résultats bruts de evaluate.py et bench.py
results/paper/          tableaux et figures du papier (refaits par report.py)
```

## Protocole (gelé pour l'évaluation finale)

- **TRAIN** : images normales d'entraînement du détecteur ; la mémoire ReCover en est tirée.
- **CAL** : images normales mises de côté ; donnent τ, r et le seuil image T_img (99ᵉ percentile).
- **TEST** : jeu de test officiel, évaluation uniquement.
- Réglages de ReCover : F = 1 % des patchs TRAIN les moins bien reconstruits ; r = 10ᵉ percentile des distances CAL → F ;
  τ = 99ᵉ percentile des erreurs CAL.
