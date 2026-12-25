# Répétitions pal4 vs pal4-q64 — médiane et dispersion

Sources : campagne initiale (`ane/`) + répétitions `ane-rep1..3`.
Runs en échec exclus (returncode != 0 ou timing incomplet).
`total_seconds` hors imports Python ; `wall_seconds` = commande froide, imports inclus.

| Clip | Config | n | Préfill méd (s) | min | max | Décode méd (s) | tok/s méd | Total méd (s) | Wall méd (s) |
|---|---|---|---|---|---|---|---|---|---|
| en_clean_03 | pal4 | 4 | 0.837 | 0.287 | 0.895 | 1.34 | 40.4 | 4.18 | 7.7 |
| en_clean_03 | pal4-q64 | 3 | 0.678 | 0.133 | 0.722 | 1.43 | 37.7 | 4.04 | 7.5 |
| en_clean_05 | pal4 | 4 | 0.855 | 0.837 | 0.877 | 1.69 | 43.1 | 4.40 | 7.8 |
| en_clean_05 | pal4-q64 | 3 | 0.665 | 0.149 | 0.676 | 1.83 | 40.0 | 4.42 | 7.9 |
| en_other_05 | pal4 | 4 | 0.851 | 0.272 | 0.879 | 1.91 | 38.2 | 4.63 | 8.1 |
| en_other_05 | pal4-q64 | 3 | 0.655 | 0.654 | 0.694 | 2.02 | 36.1 | 4.83 | 8.3 |
| fr_10 | pal4 | 4 | 0.866 | 0.840 | 0.887 | 4.12 | 35.0 | 6.73 | 10.2 |
| fr_10 | pal4-q64 | 3 | 0.679 | 0.154 | 0.695 | 4.19 | 34.4 | 6.52 | 9.9 |
| fr_10_noise15 | pal4 | 4 | 0.581 | 0.284 | 0.857 | 4.13 | 34.9 | 6.76 | 10.2 |
| fr_10_noise15 | pal4-q64 | 3 | 0.676 | 0.657 | 0.685 | 4.23 | 34.0 | 6.59 | 10.0 |
| en_clean_14 | pal4 | 1 | 0.843 | 0.843 | 0.843 | 5.49 | 34.2 | 10.58 | 15.0 |
| en_clean_14 | pal4-q64 | 1 | 0.678 | 0.678 | 0.678 | 5.65 | 33.3 | 10.04 | 13.8 |
| fr_13 | pal4 | 1 | 0.841 | 0.841 | 0.841 | 5.63 | 32.0 | 9.40 | 12.8 |
| fr_13 | pal4-q64 | 1 | 0.677 | 0.677 | 0.677 | 5.66 | 31.8 | 9.72 | 14.4 |

## Agrégat (tous clips et runs confondus)

| Config | n runs | Préfill méd (s) | Décode méd (s) | Total méd (s) | Wall méd (s) |
|---|---|---|---|---|---|
| pal4 | 22 | 0.848 | 2.21 | 4.96 | 8.6 |
| pal4-q64 | 17 | 0.676 | 2.05 | 4.99 | 8.5 |

## Lecture

- Le préfill q8 est stable autour de 0,84–0,87 s, avec des outliers rapides à 0,27–0,29 s.
- Le préfill q64 est **bimodal** : soit ~0,13–0,15 s (régime rapide déjà observé sur
  `test_fr`), soit ~0,65–0,69 s. Sa médiane (~0,66–0,68 s) ne gagne que ~0,17 s sur q8.
- Le décodage q64 est systématiquement **plus lent** de ~4–6 % que q8 (assets plus gros,
  deux spécialisations résidentes), ce qui annule le gain de préfill.
- Conclusion : le préfill n'est pas le goulot (il représente ~15–20 % du total) ;
  q64 tel qu'implémenté n'apporte pas de gain bout-en-bout significatif.
