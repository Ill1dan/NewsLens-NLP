from collections import Counter

import spacy


nlp = spacy.load("en_core_web_sm")


def analyze_linguistics(text):
    doc = nlp(text)

    sentence_count = sum(
        1 for _ in doc.sents
    )

    token_count = len(doc)

    pos_counts = Counter(
        token.pos_
        for token in doc
    )

    entity_counts = Counter(
        ent.label_
        for ent in doc.ents
    )

    entities = [
        {
            "text": ent.text,
            "label": ent.label_
        }
        for ent in doc.ents
    ]

    avg_sentence_length = (
        token_count / sentence_count
        if sentence_count > 0
        else 0
    )

    return {
        "sentence_count": sentence_count,
        "token_count": token_count,

        "noun_count":
            pos_counts.get("NOUN", 0),

        "verb_count":
            pos_counts.get("VERB", 0),

        "adjective_count":
            pos_counts.get("ADJ", 0),

        "adverb_count":
            pos_counts.get("ADV", 0),

        "proper_noun_count":
            pos_counts.get("PROPN", 0),

        "entity_count":
            len(doc.ents),

        "person_count":
            entity_counts.get("PERSON", 0),

        "org_count":
            entity_counts.get("ORG", 0),

        "gpe_count":
            entity_counts.get("GPE", 0),

        "date_count":
            entity_counts.get("DATE", 0),

        "avg_sentence_length":
            round(
                avg_sentence_length,
                2
            ),

        "entities":
            entities
    }