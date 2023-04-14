# This file provides utility functions required by BERT model.
import json
import torch
import mlflow
import nltk
import re 
import string
from nltk.tokenize import TweetTokenizer
from nltk.stem import PorterStemmer
from transformers import BertForSequenceClassification
import pyspark.sql.functions as F
import pyspark.sql.types as T

class BERTutils:
    """
    Utility class for BERT Model
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def load(self, path):
        """
        :param path: Path to directory containing pytorch BERT model files (pytorch_model.bin and config.json)
        :returns: BERT model
        """

        model = mlflow.pytorch.load_model(path)
   
        return model

    def predict(self, model, encoding):
        """
        Return model predictions for input encoding using input model

        :param model: BERT trained model
        :param encoding: Encoded text input with encoding extracted by
                         BertTokenizer
        :returns: Prediction for the task
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_input = encoding['input_ids'].squeeze(1).to(device)
        mask = encoding['attention_mask'].to(device)
        outputs = model(model_input, mask)
        predictions = outputs.logits.argmax(dim=1)

        return json.dumps({'predictions': predictions.tolist()})

    def encode(self, words):
        """
        Generates encoding input for BERT using BertTokenizer
        :param image: A sentence AS A STRING! (NOT A LIST OF STRINGS)
        :returns: Encoded input for BERT model
        """
        encoding = self.tokenizer(words, padding='max_length', max_length = 512, truncation=True, return_tensors="pt")
        return encoding

def clean_text(text):
    # Remove punctuation:
    no_punct = "".join([char for char in str(text) if char not in string.punctuation]) 
    # Remove numbers:
    no_numb = ' '.join(w.lower() for w in no_punct.split() if not any(x.isdigit() for x in w))
    # Remove words with 3 characters or less:
    only_long = [word for word in no_numb.split() if len(word)> 3]

    return only_long


def get_dataset(df):

    df = df.reset_index()
    
    labels = []
    words = []
    
    for index, row in df.iterrows():
        # intent = row['intents'][0]
        sentence = row['words']
   
        cleaned_sentence = clean_text(sentence)
            
        words.append(" ".join(cleaned_sentence))
        # labels.append(intent)
    df['words'] = words
    # df['label'] = intent
        
    return df[['words']]