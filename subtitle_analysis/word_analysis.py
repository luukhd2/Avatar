"""
natural language processing using spaCy.

/usr/bin/python3
"""
import pathlib
import spacy
from collections import defaultdict
from collections import Counter



def _load_spacy_model(model_name="ru_core_news_lg"):
    """Load the specified spaCy model safely, with fallback and clear errors.
    
    ru_core_news_lg: more accurate, slower
    ru_core_news_sm: faster, less accurate
    """
    try:
        nlp = spacy.load(model_name)
    except OSError:
        # python -m spacy download ru_core_news_sm
        raise OSError(
            f"SpaCy model '{model_name}' is not installed. "
            f"Please install it using the command:\n\n"
            f"    python -m spacy download {model_name}\n"
        )
    return nlp



def _get_lemma_frequencies_for_texts(texts, nlp, include_stopwords=False):
    """
    texts      : iterable of strings (e.g. [big_text] or list of paragraphs)
    include_stopwords : whether to keep stop words like 'the', 'and', etc.

    Returns list of dicts, sorted by lemma frequency:
    [
      {"rank": 1, "lemma": "be", "count": 1234, "forms": [("is", 500), ("are", 300), ...]},
      ...
    ]
    """
    lemma_counts = Counter()
    form_counts = defaultdict(Counter)

    # nlp.pipe is efficient for large input
    for doc in nlp.pipe(texts):
        for token in doc:
            # Skip spaces and punctuation
            if token.is_space or token.is_punct:
                continue
            # Optionally skip stop words
            if not include_stopwords and token.is_stop:
                continue

            lemma = token.lemma_.lower()
            form = token.text.lower()

            lemma_counts[lemma] += 1
            form_counts[lemma][form] += 1

    ranked = []
    for rank, (lemma, total_count) in enumerate(lemma_counts.most_common(), start=1):
        forms_sorted = form_counts[lemma].most_common()
        ranked.append(
            {
                "rank": rank,
                "lemma": lemma,
                "count": total_count,
                "forms": forms_sorted,
            }
        )
    return ranked


def _example():
    m = _load_spacy_model()
    text = "Привет, как дела? Приветствую тебя! Дела идут хорошо. Как твои дела? Раньше делами не уделял внимания."
    doc = m(text)
    clusters = defaultdict(set)
    for token in doc:
        if token.is_alpha:
            clusters[token.lemma_].add(token.text)
    for lemma, forms in clusters.items():
        print(lemma, "->", forms)


def _example_freqs():
    m = _load_spacy_model()
    texts = [
        "Привет, как дела? Приветствую тебя! Дела идут хорошо.",
        "Как твои дела? Раньше делами не уделял внимания.",
        "Сегодня хорошие дела ждут нас впереди.",
        "Дела важнее слов.",
        "Как у тебя дела сегодня?",
    ]
    freqs = _get_lemma_frequencies_for_texts(texts, m, include_stopwords=False)
    for entry in freqs:
        print(entry)


if __name__ == "__main__":
    _example()
    print("\n---\n")
    _example_freqs()
