'''
This function applies multilingual sentiment analysis over the input text.
It can now handle English, Chinese, and several other languages.
'''

from transformers import pipeline
import re

# Initialize the multilingual sentiment analysis pipeline
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

def is_valid_text(text):
    '''
    Validate input text:
    - Must contain at least one word with 3+ letters (alphabetic or CJK)
    - Reject if input is mostly random characters, numbers, or symbols
    '''
    if not text or not isinstance(text, str):
        return False

    # Extract words with letters (length >= 3)
    words = re.findall(r"\b[a-zA-Z\u4e00-\u9fff]{3,}\b", text)

    # If no valid words found, reject
    if not words:
        return False

    # Reject if text is just one repeated/random word (likely gibberish)
    if len(set(words)) == 1 and len(words) == 1:
        return False

    return True


def sentiment_analyzer(text_to_analyse):
    '''
    Receives text and returns sentiment label and score.
    Invalid inputs return {"label": None, "score": None}.
    '''
    if not is_valid_text(text_to_analyse):
        return {"label": None, "score": None}

    try:
        result = sentiment_pipeline(text_to_analyse)[0]

        label = result['label']   # Example: '5 stars'
        score = result['score']   # Confidence score

        # Convert label to simple Positive/Neutral/Negative
        if '1' in label or '2' in label:
            label_simple = 'Negative'
        elif '3' in label:
            label_simple = 'Neutral'
        else:
            label_simple = 'Positive'

        return {"label": label_simple, "score": round(score, 3)}

    except Exception:
        return {"label": None, "score": None}
