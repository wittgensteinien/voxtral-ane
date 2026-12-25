# Scaling du contexte du décodeur pal4 (2 chunks 13L + lm_head, ANE)

Script : `scripts/context_bench.py`, assets `pal4` (prefill q8, decode q8),
entrées tuilées depuis les ground truths HF (`input_source=tiled_hf`), contexte 512.
Décode greedy d'un token par passe, 16 pas demandés ; ignoré si n + 16 > 512.
Mesures unitaires par cas, processus dédié ; ce ne sont pas des médianes de répétitions.

| Context (tokens) | Statut | Préfill (s) | Batches q8 | ms/token | Décode (tok/s) | Chargement (s) | RSS max (GiB) |
|---|---|---|---|---|---|---|---|
| 64 | ok | 0.42 | 8 | 6.61 | 15.96 | 0.37 | 1.72 |
| 128 | ok | 0.69 | 16 | 5.43 | 16.72 | 0.61 | 1.72 |
| 256 | ok | 1.30 | 32 | 5.08 | 16.65 | 0.34 | 1.72 |
| 384 | ok | 1.93 | 48 | 5.02 | 17.07 | 0.32 | 1.72 |
| 448 | ok | 2.24 | 56 | 5.00 | 16.96 | 0.53 | 1.72 |
| 480 | ok | 2.40 | 60 | 5.00 | 16.85 | 0.33 | 1.72 |
| 496 | ok | 2.48 | 62 | 5.00 | 16.92 | 0.34 | 1.72 |
| 512 | ok | 2.54 | 64 | 4.96 | ignoré (n=512 + 16 pas > ctx=512 : decode ignoré (ne pas déborder le contexte)) | 0.67 | 1.72 |

## Lecture

- **Préfill linéaire** : 4.96–6.61 ms/token
  de 64 à 512 tokens, sans rupture ; un prefill plein de 512 tokens coûte
  2.54 s (64 batches q8).
- **Décode indépendant de la longueur de contexte** : 15.96–17.07 tok/s
  de n=64 à n=496 (médiane 16.85), en greedy mono-token.
  La lecture du cache KV n'est pas le goulot à ces tailles.
- **Aucun échec de résidence/chargement** jusqu'à ctx 512 avec 2 chunks + lm_head ;
  RSS max observée 1.72 GiB par processus.
- Conséquence : la limite pour les audios longs est l'**encodeur** (t-mel 1600/3000)
  et non le contexte du décodeur ; `en_long_35` (bound 491) tiendrait côté décodeur.
