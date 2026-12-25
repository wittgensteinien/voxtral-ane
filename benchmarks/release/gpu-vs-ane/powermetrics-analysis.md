# Analyse exploratoire des bruts powermetrics

> **Statut : alignement estimé, pas une validation de release.** 
> Les moyennes `full_capture` mélangent chargement, warmup et runs chauds. 
> Les fenêtres chaud utilisent un alignement estimé depuis les birthtimes atomiques. 
> Aucune conclusion sur l’exclusivité ANE ou le « % GPU » n’est déduite de ces seuls fichiers.

- Schéma : `powermetrics-analysis/1`
- Archive : `~/.local/share/voxtral-ane-bench-archive/2026-12-25T16-02-35Z`
- Campagne : `2026-12-25T16:02:35+00:00`
- SHA256 source du benchmark : `acf3e69ec0a735f376a39aba5e08435399a120924dc3be5ed1cc8e6277b847ef`
- SHA256 du manifeste d’archive : `59bf5cb144aa1f4eb809f55e3b05ff479c36774310744504a6cb0353b293897c`
- SHA256 du sidecar de timing : `a801d72521db1c3bdabeea5233148863d5f4a47369421c5381cc09ccd0c6e02d`
- SHA256 du script d’analyse : `1b5edc5dbe9fcf81595aa66f6da6d0dcb4d3aa2f71285791651a50303a196871`
- Décalage appliqué : 0.0 s
- Sensibilité : ±0.75 s
- `release_power_metrics_validated` : **False**

## 1. Ce que les fichiers contiennent

Les sections `Processor usage` et `GPU usage` sont conservées séparément. 
En particulier, `Processor usage / GPU Power` et `GPU usage / GPU Power` sont **deux séries distinctes** ; 
elles ne sont jamais additionnées ni moyennées entre elles.

- **Échantillons analysés : 7864.**
- **Valeurs de puissance manquantes : 0 ; lignes de puissance non parsées : 0.**
- **Résidu maximal `|Combined − (CPU+GPU+ANE)|` : 1.000 mW**, compatible avec les arrondis affichés.

| Config | Cas | Samples | elapsed min/max (ms) | Résidu timestamp max (s) | Recoupement birthtime (s) | Birthtime brut plausible |
|---|---|---:|---:|---:|---:|---|
| ane-pal4-greedy | en_long_58 | 1257 | 206.6/232.7 | 0.583 | 0.045 | True |
| ane-pal4-greedy | fr_10 | 236 | 206.3/227.3 | 0.559 | 1185.239 | False |
| ane-pal4-greedy | fr_long_24 | 448 | 206.5/227.6 | 0.549 | 0.024 | True |
| ane-pal4-spec32 | en_long_58 | 754 | 206.5/229.6 | 0.575 | 0.030 | True |
| ane-pal4-spec32 | fr_10 | 142 | 206.9/226.4 | 0.572 | 0.024 | True |
| ane-pal4-spec32 | fr_long_24 | 259 | 206.4/227.0 | 0.573 | 0.028 | True |
| hf-mps-fp16 | en_long_58 | 3054 | 206.7/444.7 | 0.588 | 0.069 | True |
| hf-mps-fp16 | fr_10 | 555 | 206.9/225.6 | 0.598 | 0.039 | True |
| hf-mps-fp16 | fr_long_24 | 1159 | 206.6/224.9 | 0.615 | 0.068 | True |

## 2. Moyennes sur capture complète — phases mélangées

Pondération par recouvrement des intervalles `elapsed`. **Ne pas comparer ces moyennes comme si elles étaient chaud-only.**

| Config | Cas | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Samples |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ane-pal4-greedy | en_long_58 | 342.7 | 17.3 | 1958.1 | 2318.1 | 17.3 | 2.8 | 1257 |
| ane-pal4-greedy | fr_10 | 1369.1 | 10.8 | 1797.3 | 3177.2 | 10.8 | 1.9 | 236 |
| ane-pal4-greedy | fr_long_24 | 809.6 | 11.3 | 2117.1 | 2938.0 | 11.3 | 2.1 | 448 |
| ane-pal4-spec32 | en_long_58 | 358.2 | 25.2 | 1742.7 | 2126.1 | 25.1 | 3.4 | 754 |
| ane-pal4-spec32 | fr_10 | 862.8 | 16.5 | 1602.4 | 2481.6 | 16.5 | 2.4 | 142 |
| ane-pal4-spec32 | fr_long_24 | 536.9 | 15.5 | 1915.5 | 2468.0 | 15.5 | 2.4 | 259 |
| hf-mps-fp16 | en_long_58 | 2777.3 | 4454.3 | 1.5 | 7233.2 | 4454.3 | 52.5 | 3054 |
| hf-mps-fp16 | fr_10 | 2357.5 | 3787.2 | 0.0 | 6144.6 | 3787.2 | 53.2 | 555 |
| hf-mps-fp16 | fr_long_24 | 2092.9 | 4433.4 | 0.1 | 6526.4 | 4433.4 | 56.5 | 1159 |

## 3. Fenêtre `hot_all` — alignement estimé

La couverture est le minimum des couvertures des cinq métriques de puissance divisé par la durée de la fenêtre.

Le décalage de sensibilité de ±0.75 s n’est **pas un intervalle de confiance**. Le résidu maximal observé est de 0.615 s ; la plage teste la robustesse aux décalages, sans couvrir tous les biais de mesure ou de sémantique des capteurs.

| Config | Cas | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ane-pal4-greedy | en_long_58 | 302.7 | 18.4 | 1994.2 | 2315.3 | 18.5 | 2.8 | 100.0 % |
| ane-pal4-greedy | fr_10 | 1035.1 | 9.6 | 2154.6 | 3199.2 | 9.6 | 1.7 | 100.0 % |
| ane-pal4-greedy | fr_long_24 | 817.8 | 11.3 | 2223.9 | 3052.9 | 11.3 | 2.1 | 100.0 % |
| ane-pal4-spec32 | en_long_58 | 277.5 | 28.9 | 1798.2 | 2104.6 | 28.8 | 3.8 | 100.0 % |
| ane-pal4-spec32 | fr_10 | 395.8 | 18.0 | 1842.4 | 2256.3 | 18.0 | 2.6 | 100.0 % |
| ane-pal4-spec32 | fr_long_24 | 293.7 | 14.5 | 2097.8 | 2406.1 | 14.5 | 2.3 | 100.0 % |
| hf-mps-fp16 | en_long_58 | 2390.1 | 4343.9 | 2.0 | 6735.9 | 4343.8 | 52.3 | 100.0 % |
| hf-mps-fp16 | fr_10 | 1913.1 | 4588.5 | 0.0 | 6501.6 | 4588.6 | 64.1 | 100.0 % |
| hf-mps-fp16 | fr_long_24 | 2036.0 | 4733.0 | 0.0 | 6769.0 | 4733.0 | 60.3 | 100.0 % |

### Sensibilité de `hot_all` à un décalage de ±0.75 s

| Config | Cas | Métrique | Moyenne min | Moyenne max |
|---|---|---|---:|---:|
| ane-pal4-greedy | en_long_58 | cpu_power_mw | 292.1 | 310.2 |
| ane-pal4-greedy | en_long_58 | processor_gpu_power_mw | 18.4 | 18.5 |
| ane-pal4-greedy | en_long_58 | ane_power_mw | 1994.2 | 1994.8 |
| ane-pal4-greedy | en_long_58 | combined_power_mw | 2305.0 | 2323.4 |
| ane-pal4-greedy | en_long_58 | gpu_usage_power_mw | 18.4 | 18.5 |
| ane-pal4-greedy | en_long_58 | gpu_hw_active_residency_percent | 2.8 | 2.8 |
| ane-pal4-greedy | fr_10 | cpu_power_mw | 971.7 | 1050.2 |
| ane-pal4-greedy | fr_10 | processor_gpu_power_mw | 9.4 | 9.6 |
| ane-pal4-greedy | fr_10 | ane_power_mw | 2140.5 | 2156.9 |
| ane-pal4-greedy | fr_10 | combined_power_mw | 3138.1 | 3200.1 |
| ane-pal4-greedy | fr_10 | gpu_usage_power_mw | 9.5 | 9.6 |
| ane-pal4-greedy | fr_10 | gpu_hw_active_residency_percent | 1.7 | 1.7 |
| ane-pal4-greedy | fr_long_24 | cpu_power_mw | 783.6 | 830.4 |
| ane-pal4-greedy | fr_long_24 | processor_gpu_power_mw | 11.3 | 11.3 |
| ane-pal4-greedy | fr_long_24 | ane_power_mw | 2223.9 | 2227.0 |
| ane-pal4-greedy | fr_long_24 | combined_power_mw | 3019.6 | 3068.7 |
| ane-pal4-greedy | fr_long_24 | gpu_usage_power_mw | 11.3 | 11.4 |
| ane-pal4-greedy | fr_long_24 | gpu_hw_active_residency_percent | 2.1 | 2.1 |
| ane-pal4-spec32 | en_long_58 | cpu_power_mw | 264.3 | 286.4 |
| ane-pal4-spec32 | en_long_58 | processor_gpu_power_mw | 28.8 | 28.9 |
| ane-pal4-spec32 | en_long_58 | ane_power_mw | 1785.8 | 1798.8 |
| ane-pal4-spec32 | en_long_58 | combined_power_mw | 2092.0 | 2104.6 |
| ane-pal4-spec32 | en_long_58 | gpu_usage_power_mw | 28.8 | 28.9 |
| ane-pal4-spec32 | en_long_58 | gpu_hw_active_residency_percent | 3.8 | 3.8 |
| ane-pal4-spec32 | fr_10 | cpu_power_mw | 383.0 | 410.8 |
| ane-pal4-spec32 | fr_10 | processor_gpu_power_mw | 18.0 | 18.5 |
| ane-pal4-spec32 | fr_10 | ane_power_mw | 1842.4 | 1881.5 |
| ane-pal4-spec32 | fr_10 | combined_power_mw | 2256.3 | 2282.6 |
| ane-pal4-spec32 | fr_10 | gpu_usage_power_mw | 18.0 | 18.5 |
| ane-pal4-spec32 | fr_10 | gpu_hw_active_residency_percent | 2.6 | 2.6 |
| ane-pal4-spec32 | fr_long_24 | cpu_power_mw | 265.4 | 313.0 |
| ane-pal4-spec32 | fr_long_24 | processor_gpu_power_mw | 14.5 | 14.6 |
| ane-pal4-spec32 | fr_long_24 | ane_power_mw | 2097.8 | 2121.8 |
| ane-pal4-spec32 | fr_long_24 | combined_power_mw | 2379.3 | 2449.5 |
| ane-pal4-spec32 | fr_long_24 | gpu_usage_power_mw | 14.5 | 14.6 |
| ane-pal4-spec32 | fr_long_24 | gpu_hw_active_residency_percent | 2.3 | 2.3 |
| hf-mps-fp16 | en_long_58 | cpu_power_mw | 2388.7 | 2391.9 |
| hf-mps-fp16 | en_long_58 | processor_gpu_power_mw | 4335.4 | 4351.2 |
| hf-mps-fp16 | en_long_58 | ane_power_mw | 2.0 | 2.0 |
| hf-mps-fp16 | en_long_58 | combined_power_mw | 6729.3 | 6741.9 |
| hf-mps-fp16 | en_long_58 | gpu_usage_power_mw | 4335.4 | 4351.2 |
| hf-mps-fp16 | en_long_58 | gpu_hw_active_residency_percent | 52.2 | 52.3 |
| hf-mps-fp16 | fr_10 | cpu_power_mw | 1897.8 | 1931.9 |
| hf-mps-fp16 | fr_10 | processor_gpu_power_mw | 4536.1 | 4648.1 |
| hf-mps-fp16 | fr_10 | ane_power_mw | 0.0 | 0.0 |
| hf-mps-fp16 | fr_10 | combined_power_mw | 6468.0 | 6545.9 |
| hf-mps-fp16 | fr_10 | gpu_usage_power_mw | 4536.1 | 4649.0 |
| hf-mps-fp16 | fr_10 | gpu_hw_active_residency_percent | 63.5 | 64.6 |
| hf-mps-fp16 | fr_long_24 | cpu_power_mw | 2029.3 | 2054.2 |
| hf-mps-fp16 | fr_long_24 | processor_gpu_power_mw | 4706.5 | 4755.5 |
| hf-mps-fp16 | fr_long_24 | ane_power_mw | 0.0 | 0.1 |
| hf-mps-fp16 | fr_long_24 | combined_power_mw | 6760.8 | 6784.8 |
| hf-mps-fp16 | fr_long_24 | gpu_usage_power_mw | 4705.9 | 4755.7 |
| hf-mps-fp16 | fr_long_24 | gpu_hw_active_residency_percent | 60.0 | 60.6 |

## 4. Contexte du benchmark — wall et qualité

Ces champs viennent des JSON du benchmark, pas de powermetrics. Ils servent à relire les signaux de puissance sans confondre latence, qualité et énergie.

| Config | Cas | Wall médian (s) | RTF | Tokens médians | WER vérité | WER vs HF | IDs identiques intra-config |
|---|---|---:|---:|---:|---:|---:|---|
| ane-pal4-greedy | en_long_58 | 65.786 | 1.133 | 810 | 0.0068 | 0.0000 | True |
| ane-pal4-greedy | fr_10 | 10.159 | 0.952 | 144 | 0.0000 | 0.0000 | True |
| ane-pal4-greedy | fr_long_24 | 21.997 | 0.888 | 320 | 0.0448 | 0.0435 | True |
| ane-pal4-spec32 | en_long_58 | 38.348 | 0.660 | 810 | 0.0068 | 0.0000 | True |
| ane-pal4-spec32 | fr_10 | 6.501 | 0.609 | 144 | 0.0000 | 0.0000 | True |
| ane-pal4-spec32 | fr_long_24 | 12.386 | 0.500 | 320 | 0.0448 | 0.0435 | True |
| hf-mps-fp16 | en_long_58 | 167.697 | 2.888 | 736 | 0.0068 | — | True |
| hf-mps-fp16 | fr_10 | 23.665 | 2.218 | 144 | 0.0000 | — | True |
| hf-mps-fp16 | fr_long_24 | 53.111 | 2.145 | 320 | 0.0448 | — | True |


`IDs identiques intra-config` compare les runs chauds **au sein de chaque configuration** ; cela ne prouve ni égalité greedy/spec32 ni égalité avec HF. Sur `en_long_58`, les tokens ANE et HF ne sont pas directement comparables à cause du découpage VAD et des chevauchements.

## 5. Énergie SYSTÈME estimée pendant `hot_all`

Formule : `énergie (J) = puissance combinée moyenne (mW) × durée (s) / 1000`. 
La valeur par run divise par le nombre de runs chauds. **Il s’agit de la puissance système combinée pendant la fenêtre, pas de l’énergie du modèle seul** : le CPU et les tâches d’arrière-plan sont inclus.

`J/run/seconde audio source` normalise par la durée du clip source, pas par la somme des tranches effectivement traitées. `J/run/1k tokens` n’est pas directement comparable sur `en_long_58`, où le VAD produit un nombre de tokens différent de HF.

| Config | Cas | Combiné W | ANE W | GPU usage W | Énergie tous runs (J) | J/run | J/run/seconde audio source | J/run/1k tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ane-pal4-greedy | en_long_58 | 2.315 | 1.994 | 0.018 | 453.38 | 151.13 | 2.602 | 186.576 |
| ane-pal4-greedy | fr_10 | 3.199 | 2.155 | 0.010 | 99.31 | 33.10 | 3.102 | 229.879 |
| ane-pal4-greedy | fr_long_24 | 3.053 | 2.224 | 0.011 | 205.65 | 68.55 | 2.769 | 214.217 |
| ane-pal4-spec32 | en_long_58 | 2.105 | 1.798 | 0.029 | 245.45 | 81.82 | 1.409 | 101.009 |
| ane-pal4-spec32 | fr_10 | 2.256 | 1.842 | 0.018 | 44.20 | 14.73 | 1.381 | 102.313 |
| ane-pal4-spec32 | fr_long_24 | 2.406 | 2.098 | 0.015 | 89.51 | 29.84 | 1.205 | 93.236 |
| hf-mps-fp16 | en_long_58 | 6.736 | 0.002 | 4.344 | 3281.52 | 1093.84 | 18.837 | 1486.195 |
| hf-mps-fp16 | fr_10 | 6.502 | 0.000 | 4.589 | 460.77 | 153.59 | 14.395 | 1066.597 |
| hf-mps-fp16 | fr_long_24 | 6.769 | 0.000 | 4.733 | 1146.00 | 382.00 | 15.428 | 1193.754 |

## 6. Comparaisons directes par cas

| Cas | Speedup greedy vs HF | Speedup spec32 vs HF | Speedup spec32 vs greedy | Combiné HF / greedy / spec32 (W) | J/run HF / greedy / spec32 | Réduction énergie spec32 vs HF | Réduction spec32 vs greedy |
|---|---:|---:|---:|---:|---:|---:|---:|
| fr_10 | 2.33× | 3.64× | 1.56× | 6.50 / 3.20 / 2.26 | 153.6 / 33.1 / 14.7 | 90.4 % | 55.5 % |
| fr_long_24 | 2.41× | 4.29× | 1.78× | 6.77 / 3.05 / 2.41 | 382.0 / 68.5 / 29.8 | 92.2 % | 56.5 % |
| en_long_58 | 2.55× | 4.37× | 1.72× | 6.74 / 2.32 / 2.10 | 1093.8 / 151.1 / 81.8 | 92.5 % | 45.9 % |

### Lecture des signaux par cas

- **fr_10** : ANE moyen HF/greedy/spec32 = 0.000 / 2.155 / 1.842 W ; GPU actif = 64.1 / 1.7 / 2.6 %. Énergie/run greedy vs HF : 78.4 % de moins ; spec32 vs HF : 90.4 % de moins ; spec32 vs greedy : 55.5 % de moins. Puissance combinée spec32 vs HF : 65.3 % de moins ; spec32 vs greedy : 29.5 % de moins.
- **fr_long_24** : ANE moyen HF/greedy/spec32 = 0.000 / 2.224 / 2.098 W ; GPU actif = 60.3 / 2.1 / 2.3 %. Énergie/run greedy vs HF : 82.1 % de moins ; spec32 vs HF : 92.2 % de moins ; spec32 vs greedy : 56.5 % de moins. Puissance combinée spec32 vs HF : 64.5 % de moins ; spec32 vs greedy : 21.2 % de moins.
- **en_long_58** : ANE moyen HF/greedy/spec32 = 0.002 / 1.994 / 1.798 W ; GPU actif = 52.3 / 2.8 / 3.8 %. Énergie/run greedy vs HF : 86.2 % de moins ; spec32 vs HF : 92.5 % de moins ; spec32 vs greedy : 45.9 % de moins. Puissance combinée spec32 vs HF : 68.8 % de moins ; spec32 vs greedy : 9.1 % de moins.

Ces signaux sont **compatibles avec un déplacement d’exécution vers l’ANE** dans les configurations ANE : `ANE Power` y est élevé alors qu’il est proche de zéro dans HF, et la résidence GPU active est beaucoup plus forte dans HF. Ils ne prouvent ni que tout le graphe est sur l’ANE ni que toute la différence de puissance vient du modèle.

## 7. Signaux CPU / GPU / ANE pendant `hot_all`

| Config | Cas | CPU W | ANE W | GPU usage W | GPU actif % |
|---|---|---:|---:|---:|---:|
| ane-pal4-greedy | en_long_58 | 0.303 | 1.994 | 0.018 | 2.82 |
| ane-pal4-greedy | fr_10 | 1.035 | 2.155 | 0.010 | 1.75 |
| ane-pal4-greedy | fr_long_24 | 0.818 | 2.224 | 0.011 | 2.11 |
| ane-pal4-spec32 | en_long_58 | 0.277 | 1.798 | 0.029 | 3.76 |
| ane-pal4-spec32 | fr_10 | 0.396 | 1.842 | 0.018 | 2.57 |
| ane-pal4-spec32 | fr_long_24 | 0.294 | 2.098 | 0.015 | 2.28 |
| hf-mps-fp16 | en_long_58 | 2.390 | 0.002 | 4.344 | 52.27 |
| hf-mps-fp16 | fr_10 | 1.913 | 0.000 | 4.589 | 64.10 |
| hf-mps-fp16 | fr_long_24 | 2.036 | 0.000 | 4.733 | 60.33 |

## 8. Détail des fenêtres par enfant

### ane-pal4-greedy / en_long_58

- Début parent estimé : `2026-12-25T16:21:38.797355+00:00`
- Début capture estimé : `2026-12-25T16:21:37.297355+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 4.228 | 3366.0 | 11.7 | 315.2 | 3692.9 | 11.7 | 2.2 | 100.0 % |
| warmup | 63.936 | 226.7 | 14.3 | 2018.2 | 2259.3 | 14.3 | 2.7 | 100.0 % |
| hot_all | 195.819 | 302.7 | 18.4 | 1994.2 | 2315.3 | 18.5 | 2.8 | 100.0 % |
| hot_run_1 | 65.786 | 216.2 | 14.5 | 1964.7 | 2195.5 | 14.5 | 3.0 | 100.0 % |
| hot_run_2 | 66.486 | 215.3 | 16.8 | 1962.7 | 2194.9 | 16.8 | 2.5 | 100.0 % |
| hot_run_3 | 63.547 | 483.6 | 24.3 | 2057.5 | 2565.3 | 24.3 | 2.9 | 100.0 % |

### ane-pal4-greedy / fr_10

- Début parent estimé : `2026-12-25T16:19:13.756444+00:00`
- Début capture estimé : `2026-12-25T16:19:12.256444+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : ['birthtime du brut réutilisé/incohérent : recoupement brut indisponible ; alignement fondé sur le JSON atomique et les résidus des samples']

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 7.347 | 3294.5 | 14.9 | 165.7 | 3475.1 | 14.9 | 2.3 | 100.0 % |
| warmup | 9.666 | 977.0 | 10.9 | 2186.5 | 3174.4 | 10.9 | 1.9 | 100.0 % |
| hot_all | 31.041 | 1035.1 | 9.6 | 2154.6 | 3199.2 | 9.6 | 1.7 | 100.0 % |
| hot_run_1 | 9.551 | 1822.0 | 7.7 | 2328.6 | 4158.3 | 7.7 | 1.6 | 100.0 % |
| hot_run_2 | 10.159 | 754.0 | 7.0 | 2191.9 | 2952.8 | 7.1 | 1.5 | 100.0 % |
| hot_run_3 | 11.331 | 624.0 | 13.4 | 1974.5 | 2611.9 | 13.4 | 2.1 | 100.0 % |

### ane-pal4-greedy / fr_long_24

- Début parent estimé : `2026-12-25T16:20:04.005065+00:00`
- Début capture estimé : `2026-12-25T16:20:02.505065+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 4.253 | 3087.6 | 11.4 | 198.7 | 3297.7 | 11.4 | 1.9 | 100.0 % |
| warmup | 20.845 | 278.5 | 10.8 | 2325.8 | 2615.3 | 10.9 | 1.9 | 100.0 % |
| hot_all | 67.361 | 817.8 | 11.3 | 2223.9 | 3052.9 | 11.3 | 2.1 | 100.0 % |
| hot_run_1 | 23.475 | 381.2 | 13.7 | 2178.0 | 2572.9 | 13.7 | 2.5 | 100.0 % |
| hot_run_2 | 21.890 | 543.9 | 9.8 | 2257.4 | 2811.0 | 9.9 | 1.9 | 100.0 % |
| hot_run_3 | 21.997 | 1556.3 | 10.2 | 2239.4 | 3805.9 | 10.2 | 1.9 | 100.0 % |

### ane-pal4-spec32 / en_long_58

- Début parent estimé : `2026-12-25T16:27:30.983631+00:00`
- Début capture estimé : `2026-12-25T16:27:29.483631+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 4.280 | 3377.6 | 19.0 | 304.0 | 3700.6 | 19.0 | 2.6 | 100.0 % |
| warmup | 37.501 | 214.9 | 14.6 | 1827.4 | 2056.9 | 14.7 | 2.3 | 100.0 % |
| hot_all | 116.626 | 277.5 | 28.9 | 1798.2 | 2104.6 | 28.8 | 3.8 | 100.0 % |
| hot_run_1 | 38.348 | 270.6 | 58.3 | 1824.1 | 2153.1 | 58.2 | 6.9 | 100.0 % |
| hot_run_2 | 38.201 | 201.1 | 13.4 | 1827.9 | 2042.5 | 13.5 | 2.1 | 100.0 % |
| hot_run_3 | 40.078 | 356.9 | 15.4 | 1745.1 | 2117.5 | 15.3 | 2.4 | 100.0 % |

### ane-pal4-spec32 / fr_10

- Début parent estimé : `2026-12-25T16:26:05.414880+00:00`
- Début capture estimé : `2026-12-25T16:26:03.914880+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 3.866 | 3322.2 | 9.0 | 333.6 | 3665.0 | 9.0 | 1.8 | 100.0 % |
| warmup | 4.891 | 612.2 | 16.0 | 2180.9 | 2809.1 | 16.0 | 2.3 | 100.0 % |
| hot_all | 19.590 | 395.8 | 18.0 | 1842.4 | 2256.3 | 18.0 | 2.6 | 100.0 % |
| hot_run_1 | 6.494 | 562.0 | 17.1 | 1855.7 | 2434.8 | 17.2 | 2.6 | 100.0 % |
| hot_run_2 | 6.501 | 215.9 | 15.8 | 1853.2 | 2085.0 | 15.8 | 2.4 | 100.0 % |
| hot_run_3 | 6.595 | 409.5 | 21.0 | 1818.7 | 2249.3 | 21.0 | 2.7 | 100.0 % |

### ane-pal4-spec32 / fr_long_24

- Début parent estimé : `2026-12-25T16:26:36.029987+00:00`
- Début capture estimé : `2026-12-25T16:26:34.529987+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 3.944 | 3267.9 | 21.0 | 213.6 | 3502.5 | 20.8 | 2.7 | 100.0 % |
| warmup | 11.402 | 282.5 | 15.1 | 2204.2 | 2501.9 | 15.0 | 2.4 | 100.0 % |
| hot_all | 37.200 | 293.7 | 14.5 | 2097.8 | 2406.1 | 14.5 | 2.3 | 100.0 % |
| hot_run_1 | 12.447 | 232.5 | 15.3 | 2088.6 | 2336.5 | 15.3 | 2.3 | 100.0 % |
| hot_run_2 | 12.367 | 321.8 | 13.0 | 2106.6 | 2441.5 | 13.0 | 2.2 | 100.0 % |
| hot_run_3 | 12.386 | 326.9 | 15.2 | 2098.3 | 2440.6 | 15.2 | 2.3 | 100.0 % |

### hf-mps-fp16 / en_long_58

- Début parent estimé : `2026-12-25T16:08:35.659482+00:00`
- Début capture estimé : `2026-12-25T16:08:34.159482+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 13.935 | 3743.7 | 183.6 | 0.1 | 3927.5 | 183.7 | 14.8 | 100.0 % |
| warmup | 131.078 | 4103.6 | 5497.0 | 0.0 | 9600.6 | 5497.4 | 59.2 | 100.0 % |
| hot_all | 487.166 | 2390.1 | 4343.9 | 2.0 | 6735.9 | 4343.8 | 52.3 | 100.0 % |
| hot_run_1 | 146.412 | 2581.7 | 4839.3 | 0.0 | 7421.1 | 4839.0 | 56.1 | 100.0 % |
| hot_run_2 | 167.697 | 2356.9 | 4218.4 | 5.8 | 6581.1 | 4218.4 | 52.1 | 100.0 % |
| hot_run_3 | 173.056 | 2260.0 | 4046.4 | 0.0 | 6306.3 | 4046.3 | 49.2 | 100.0 % |

### hf-mps-fp16 / fr_10

- Début parent estimé : `2026-12-25T16:02:37.528673+00:00`
- Début capture estimé : `2026-12-25T16:02:36.028673+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 14.281 | 5159.1 | 31.5 | 0.0 | 5190.5 | 31.3 | 12.6 | 100.0 % |
| warmup | 27.140 | 2078.9 | 4121.5 | 0.0 | 6200.4 | 4121.4 | 52.2 | 100.0 % |
| hot_all | 70.871 | 1913.1 | 4588.5 | 0.0 | 6501.6 | 4588.6 | 64.1 | 100.0 % |
| hot_run_1 | 23.405 | 1896.4 | 4659.3 | 0.0 | 6555.7 | 4662.9 | 64.5 | 100.0 % |
| hot_run_2 | 23.665 | 1885.2 | 4644.1 | 0.0 | 6529.4 | 4640.7 | 64.8 | 100.0 % |
| hot_run_3 | 23.801 | 1957.1 | 4463.6 | 0.0 | 6420.7 | 4463.7 | 63.0 | 100.0 % |

### hf-mps-fp16 / fr_long_24

- Début parent estimé : `2026-12-25T16:04:33.578342+00:00`
- Début capture estimé : `2026-12-25T16:04:32.078342+00:00`
- Grade : `estimated_from_atomic_result_birthtime_not_release_grade`
- Avertissements : aucun

| Fenêtre | Durée (s) | CPU mW | GPU processeur mW | ANE mW | Combiné mW | GPU usage mW | GPU actif % | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 13.905 | 2978.0 | 189.3 | 0.0 | 3167.2 | 189.1 | 18.0 | 100.0 % |
| warmup | 53.954 | 1880.6 | 4931.5 | 0.0 | 6812.1 | 4931.4 | 58.5 | 100.0 % |
| hot_all | 169.301 | 2036.0 | 4733.0 | 0.0 | 6769.0 | 4733.0 | 60.3 | 100.0 % |
| hot_run_1 | 52.144 | 1842.2 | 5181.3 | 0.0 | 7023.6 | 5181.4 | 64.7 | 100.0 % |
| hot_run_2 | 53.111 | 1775.7 | 5043.1 | 0.0 | 6818.7 | 5044.7 | 63.2 | 100.0 % |
| hot_run_3 | 64.047 | 2409.6 | 4111.0 | 0.0 | 6520.5 | 4109.5 | 54.4 | 100.0 % |

## 9. Conclusion opérationnelle — limitée à ces fichiers

- **Vitesse** : spec32 est 3.64–4.37× plus rapide que HF sur les médianes chaud de ces cas.
- **Puissance système moyenne pendant `hot_all`** : spec32 est 64.5–68.8 % en dessous de HF.
- **Énergie système estimée par run** : spec32 est 90.4–92.5 % en dessous de HF et 45.9–56.5 % en dessous de greedy.
- **Signal device** : `ANE Power` moyen est de 1.798–2.224 W dans les configurations ANE, contre 0.000–0.002 W dans HF. C’est un indice fort de sollicitation de l’ANE, pas une preuve d’exclusivité.
- **Couverture des fenêtres chaud** : 100.0–100.0 %. La sensibilité de décalage est détaillée section 3 ; elle ne supprime pas l’incertitude de méthode.
- **À ne pas extrapoler** : ces valeurs ne donnent ni l’énergie du modèle seul, ni une consommation batterie, ni un résultat universel sur d’autres clips, modèles ou machines.

## 10. Limites obligatoires de lecture

- Les moyennes de puissance sont des estimations sur échantillons, pas des mesures énergie intégrales certifiées.
- Le birthtime du JSON atomique inclut un petit overhead après `parent_wall` ; le décalage est donc estimé, pas exact.
- Un brut réutilisé peut avoir un ancien birthtime : le recoupement brut est signalé `raw_birthtime_plausible=false` et n’est pas utilisé pour l’alignement principal.
- Les timestamps des samples sont arrondis à la seconde ; les `elapsed` fournissent la durée relative, pas une horloge absolue parfaite.
- Les deux séries `GPU Power` peuvent avoir des sémantiques ou des rails différents : aucune fusion n’est faite sans documentation supplémentaire.
- `GPU HW active residency` est une résidence matérielle rapportée par powermetrics, pas une preuve que tout le modèle utilise le GPU ou l’ANE.
- Les speedups comparent des pipelines complets (matériel, runtime, palettisation, décodage), pas l’ANE seul à précision égale ; `en_long_58` ajoute VAD contre mono-passe HF.
- Sur `en_long_58`, les normalisations par token et par seconde audio traitée ne sont pas directement comparables : tokens et chevauchements VAD diffèrent. Préférer les valeurs par run et par seconde audio **source**, avec cette réserve.
- Pour une métrique de release, il faudra instrumenter des timestamps absolus explicites au départ/à la fin de chaque run chaud ou valider une méthode d’alignement indépendante.
