'''
This function applies multilingual sentiment analysis over the input text.
It can now handle English, Chinese, and several other languages.
'''

# Import the Hugging Face pipeline for sentiment analysis
from transformers import pipeline

# Initialize the multilingual sentiment analysis pipeline
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

def sentiment_analyzer(text_to_analyse):
    '''
    This function receives text and returns a sentiment label and score.
    Input: text_to_analyse (string)
    Output: {"label": <Positive/Neutral/Negative>, "score": <float>}
    '''
    try:
        # Run sentiment analysis using the multilingual model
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

    except Exception as e:
        # Return None if any error occurs
        return {"label": None, "score": None}
