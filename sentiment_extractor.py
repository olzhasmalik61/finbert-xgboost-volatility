import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import numpy as np


class FinBERTSentimentExtractor:
    """
    FinBERT-based sentiment extraction for financial texts.
    Pre-trained model fine-tuned on financial sentiment analysis.
    """
    
    def __init__(self, model_name="ProsusAI/finbert"):
        """
        Initialize FinBERT model and tokenizer.
        
        Args:
            model_name: HuggingFace model identifier
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Label mapping from FinBERT
        self.label_map = {
            0: "negative",
            1: "neutral",
            2: "positive"
        }
    
    def extract_sentiment(self, texts, batch_size=8):
        """
        Extract sentiment scores from a list of texts.
        
        Args:
            texts: List of strings or single string
            batch_size: Batch size for inference
        
        Returns:
            Dictionary with sentiment scores (negative, neutral, positive)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        all_scores = {
            'negative': [],
            'neutral': [],
            'positive': []
        }
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                
                for prob in probs:
                    all_scores['negative'].append(prob[0].cpu().item())
                    all_scores['neutral'].append(prob[1].cpu().item())
                    all_scores['positive'].append(prob[2].cpu().item())
        
        return all_scores
    
    def get_sentiment_features(self, texts):
        """
        Get sentiment features suitable for ML model.
        
        Args:
            texts: List of financial news or earnings summaries
        
        Returns:
            DataFrame with sentiment features
        """
        if not texts or (isinstance(texts, list) and len(texts) == 0):
            return pd.DataFrame({
                'finbert_negative': [0.0],
                'finbert_neutral': [0.33],
                'finbert_positive': [0.0],
                'finbert_sentiment_score': [0.0]
            })
        
        scores = self.extract_sentiment(texts)
        
        # Sentiment score: positive - negative (range -1 to 1)
        df = pd.DataFrame(scores)
        df['finbert_sentiment_score'] = df['positive'] - df['negative']
        
        # Rename for clarity
        df = df.rename(columns={
            'negative': 'finbert_negative',
            'neutral': 'finbert_neutral',
            'positive': 'finbert_positive'
        })
        
        return df[['finbert_negative', 'finbert_neutral', 'finbert_positive', 'finbert_sentiment_score']]
