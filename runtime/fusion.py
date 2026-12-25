"""Constantes et fonctions de fusion de textes de segments (source canonique).

Extraits de eval/long_chunk_validate.py sans modification de logique : la règle
de fusion y est documentée et validée par son `--self-test`. Ce module ne
dépend que de la bibliothèque standard afin d'être importable par
runtime/vad_chunking.py sans créer de cycle runtime/eval.

Règle : comparaison suffixe du texte accumulé / préfixe du nouveau segment sur
les mots normalisés (minuscules, apostrophe typographique ramenée à ', ponctuation
de bord retirée, accents conservés) ; pour k de MAX_OVERLAP_WORDS à 1 mots,
similarité SequenceMatcher 2*M/(len(a)+len(b)) entre les k derniers mots
accumulés et les k premiers du segment ; meilleur k retenu (à score égal, le
plus grand k l'emporte) ; jonction fiable si k >= MIN_OVERLAP_WORDS mots ET
score >= FUSION_THRESHOLD.
"""
import difflib
import string

# Règle de fusion documentée (voir docstring) : une jonction est fiable si le
# meilleur recouvrement porte sur au moins MIN_OVERLAP_WORDS mots ET atteint le
# seuil de similarité FUSION_THRESHOLD ; la recherche est bornée à
# MAX_OVERLAP_WORDS mots.
FUSION_THRESHOLD = 0.55
MIN_OVERLAP_WORDS = 3
MAX_OVERLAP_WORDS = 30

_PUNCT_BORD = string.punctuation + "«»“”‘’…—–"


# ---------------------------------------------------------------------------
# Fusion des textes de segments
# ---------------------------------------------------------------------------

def normalize_word(word):
    """Forme normalisée pour la comparaison : minuscules, apostrophes
    typographiques ramenées à ', ponctuation retirée en bord de mot.
    Les accents sont conservés."""
    return word.lower().replace("’", "'").replace("‘", "'").strip(_PUNCT_BORD)


def tokenize(text):
    """Retourne (tokens originaux, forme normalisée de chaque token)."""
    tokens = text.split()
    return tokens, [normalize_word(t) for t in tokens]


def word_similarity(a, b):
    """Similarité entre deux séquences de mots normalisés : ratio
    SequenceMatcher 2*M/(len(a)+len(b)) — 1.0 si identiques, 0.0 si aucun
    mot commun."""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def find_overlap(acc_words, seg_words, max_words=MAX_OVERLAP_WORDS):
    """Meilleur recouvrement suffixe/prefixe : pour k décroissant de max_words
    à 1, compare les k derniers mots du texte accumulé aux k premiers mots du
    segment. Retourne (k, score) ; (0, 0.0) si aucun mot commun. À score égal,
    le plus grand k l'emporte (parcours décroissant, comparaison stricte)."""
    best_k, best_score = 0, 0.0
    for k in range(min(max_words, len(acc_words), len(seg_words)), 0, -1):
        score = word_similarity(acc_words[-k:], seg_words[:k])
        if score > best_score:
            best_k, best_score = k, score
    return best_k, best_score
