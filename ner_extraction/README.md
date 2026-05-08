# Named Entity Recognition (NER)

This directory contains `ner_headlines.py`, a script demonstrating how to extract Named Entities from a list of text sequences (in this case, simulated news headlines) using `spaCy`.

## How it works

Named Entity Recognition (NER) is a subtask of information extraction that seeks to locate and classify named entities mentioned in unstructured text into pre-defined categories such as person names, organizations, locations, medical codes, time expressions, quantities, monetary values, etc.

1. **Model Loading:** The script uses spaCy's pre-trained `en_core_web_sm` model, which has been trained on a massive web corpus to recognize contextual entity patterns.
2. **Processing:** Iterating over the headlines, passing text into `nlp(text)` instantiates a `Doc` object.
3. **Extraction:** The entities are automatically populated in `doc.ents`. 
4. **Categorization:** `ent.text` represents the chunk of text, while `ent.label_` returns the classified category (for example, `ORG` for Amazon, `GPE` for Texas, `PERSON` for Tim Cook).

## How to run

```bash
uv run python ner_extraction/ner_headlines.py
```