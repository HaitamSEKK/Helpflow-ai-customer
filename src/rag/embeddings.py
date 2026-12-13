from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter

FRENCH_STOPWORDS = frozenset({
    "ai", "as", "au", "aux", "avec", "ce", "ces", "cette", "dans", "de",
    "des", "du", "elle", "en", "est", "et", "etre", "eu", "il", "ils",
    "je", "la", "le", "les", "leur", "lui", "ma", "mais", "me", "mes",
    "mon", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas", "plus",
    "pour", "qu", "que", "quel", "quelle", "quelles", "quels", "qui", "sa",
    "se", "ses", "si", "son", "sont", "sur", "ta", "te", "tes", "ton",
    "tu", "un", "une", "vos", "votre", "vous", "y",
})


def _stem_french_token(token: str) -> str:
    """Normalisation morphologique légère pour regrouper singulier/pluriel et dérivés."""
    if len(token) > 4 and token.endswith(("es", "ez", "er")):
        return token[:-2]
    if len(token) > 3 and token.endswith(("s", "x", "e")):
        return token[:-1]
    return token


def normalize_for_embedding(text: str) -> str:
    """Normalise un texte (minuscules, suppression des accents NFD, nettoyage ponctuation)."""
    lowered = text.lower()
    decomposed = unicodedata.normalize("NFD", lowered)
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9\s]", " ", without_accents)


def _hash_feature(feature: str, dimension: int) -> tuple[int, float]:
    """Projette une feature textuelle vers un index et un signe déterministes (feature hashing)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw_int = int.from_bytes(digest, "little")
    index = raw_int % dimension
    sign = 1.0 if (raw_int >> 63) == 0 else -1.0
    return index, sign


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcule la similarité cosinus entre deux vecteurs de même dimension."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Les deux vecteurs doivent avoir la même dimension.")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LocalSemanticEmbedder:
    """Générateur d'embeddings locaux déterministes (mots, racines et n-grammes)."""

    def __init__(self, dimension: int = 2048) -> None:
        if dimension <= 0:
            raise ValueError("La dimension des embeddings doit être strictement positive.")
        self.dimension = dimension

    def embed_text(self, text: str) -> list[float]:
        """Encode un texte en vecteur L2-normalisé (filtrage stopwords + TF sous-linéaire)."""
        clean = normalize_for_embedding(text)
        tokens = [
            tok for tok in clean.split()
            if len(tok) >= 2 and tok not in FRENCH_STOPWORDS
        ]
        if not tokens:
            return [0.0] * self.dimension

        vector = [0.0] * self.dimension
        counts = Counter(tokens)

        for token, freq in counts.items():
            tf_weight = 1.0 + math.log(freq)
            idx, sign = _hash_feature(f"w:{token}", self.dimension)
            vector[idx] += sign * (3.0 * tf_weight)

            stem = _stem_french_token(token)
            s_idx, s_sign = _hash_feature(f"s:{stem}", self.dimension)
            vector[s_idx] += s_sign * (2.2 * tf_weight)

            if len(stem) >= 5:
                p_idx, p_sign = _hash_feature(f"p:{stem[:5]}", self.dimension)
                vector[p_idx] += p_sign * (1.2 * tf_weight)

            padded = f"<{token}>"
            if len(padded) >= 4:
                for i in range(len(padded) - 3):
                    ngram = padded[i : i + 4]
                    n_idx, n_sign = _hash_feature(f"c4:{ngram}", self.dimension)
                    vector[n_idx] += n_sign * (0.35 * tf_weight)

        bigrams = Counter(
            f"b:{_stem_french_token(tokens[i])}_{_stem_french_token(tokens[i + 1])}"
            for i in range(len(tokens) - 1)
        )
        for bigram, freq in bigrams.items():
            b_idx, b_sign = _hash_feature(bigram, self.dimension)
            vector[b_idx] += b_sign * (1.8 * (1.0 + math.log(freq)))

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode une liste de documents."""
        return [self.embed_text(text) for text in texts]
