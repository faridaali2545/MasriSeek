"""Egyptian Arabic + MSA function words and fillers, stored in normalized form.

The raw lists are normalized at import time with the shared normalizer, so the
sets always match what queries and transcripts look like after normalization
(e.g. "على" becomes "علي", "كدة" becomes "كده").

Extend RAW_STOPWORDS / RAW_FILLERS in a pull request; never edit after the spec freeze.
"""
from __future__ import annotations

from .normalize import normalize

RAW_STOPWORDS = """
انا أنا انت إنت انتي إنتي انتو إنتو انتم احنا إحنا هو هي هما هم هيه
ده دا دي دى دول دوكهم هذا هذه هذي ذلك تلك هؤلاء اولئك هنا هناك
كده كدا كدة كدهو
في فى من على علي عن الى إلى لـ مع بين عند لحد لغاية لغايه زي زى ذي
و او أو ولا لا لأ لاء مش مو ما مافيش مفيش فيه فيها فيهم ليا ليك ليه لينا ليهم
كان كانت كانوا يكون تكون هيكون هتكون بقى بقي بقا
اللي اللى الي إللي الذي التي الذين
ان إن أن انه إنه أنه انها إنها أنها
لو اذا إذا لما عشان علشان لان لأن لإن
كمان برضه برضو برده طب طيب خلاص يعني يعنى
ايه إيه ليه فين امتى إمتى ازاي إزاي مين كام اي أي إيش
كل بعض غير حتى حتي قد لقد ثم يا
اه آه ايوه أيوه ايوة اها اوه اوكي اوك
""".split()

RAW_FILLERS = """
اه آه اها ايوه أيوه ايوة امم اممم ممم مم هممم همم ااه اوه هه ههه يعني يعنى
""".split()

STOPWORDS: frozenset[str] = frozenset(w for w in (normalize(x) for x in RAW_STOPWORDS) if w)
FILLERS: frozenset[str] = frozenset(w for w in (normalize(x) for x in RAW_FILLERS) if w)


def is_stop(word: str) -> bool:
    """True for a normalized function word or filler."""
    return word in STOPWORDS or word in FILLERS


def is_content(word: str, min_letters: int = 3) -> bool:
    """A content word: not a stop word or filler, and at least ``min_letters`` letters."""
    return not is_stop(word) and sum(ch.isalpha() for ch in word) >= min_letters
