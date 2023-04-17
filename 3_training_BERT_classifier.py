# Databricks notebook source
# MAGIC %md
# MAGIC ### Summary:
# MAGIC This script fine-tunes BERT model on a set of human-labelled document pages. Specifically, on pages human-labelled either as _changeofaddress_ or _mandates_. 
# MAGIC We are then effectively building a binary classifier to classify intent pages as either _changeofaddress_ or _mandates_. 
# MAGIC These two intents are present together in many documents, and metadata labels assign both of them at each of the document pages. 
# MAGIC This is a PoC on documents with those two specific intents. Ultimate goal is to creat a multi-class BERT classifier to differentiate across more than 2 intents.

# COMMAND ----------

# Import sentence_transformers for the embedding part (not used for BERT training)
!pip install sentence_transformers

# COMMAND ----------

# Import necessary libraries
import json
import os
import io
import nltk
import re 
import string
import time
import torch
import mlflow
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pyspark.sql.functions as F
import pyspark.sql.types as T
from nltk.tokenize import TweetTokenizer
from nltk.stem import PorterStemmer
# from nltk.corpus import stopwords
from pyspark.sql.window import Window
from mlutils.commons.config_utils import parse_config, get_config
from IPython.display import display
from torch.utils.data import DataLoader
from PIL import Image, ImageSequence
from spark_df_utils import count_human_labels, page_wise_intent_distribution, doc_wise_intent_distribution, number_of_single_and_multi_intent_pages, sampling_table, display_intent_combinations, number_of_single_and_multi_intent_docs

# COMMAND ----------

# Define display functions:
def display_doc_and_labels(images,labels,intents,nrows,ncols,pagesize,x,y):
    num_pages = len(images)
    page_counter = 0
    fig, ax = plt.subplots(nrows,ncols,figsize=[pagesize,pagesize])
    if nrows == 1:
            for i in range(ncols):
                ax[i].imshow(Image.open(io.BytesIO(images[page_counter])))
                ax[i].axis('off')
                ax[i].set_title(labels[page_counter],fontsize=20,weight='bold',color='blue')
                page_counter += 1
    else:
        for i in range(nrows):
            for j in range(ncols):
                ax[i,j].imshow(Image.open(io.BytesIO(images[page_counter])))
                ax[i,j].axis('off')
                ax[i,j].set_title(labels[page_counter],fontsize=20,weight='bold',color='blue')
                page_counter += 1
    fig.text(x,y,f'Document intent(s): {intents}', fontsize=20, color='green')

# COMMAND ----------

# Load silver table:
database = 'STANZA_PROD_TRAINING_DATA'
silver_location = database + "." + "IMAGES_SILVER_LABELLED"
silver = spark.table(silver_location).drop('version','bboxes','entities','is_job_started','is_missing_data','raw_labelling_output','is_skipped','labelling_job_name')
# Get human-labelled data from the silver table:
labelled = silver.filter(silver.is_labelling_success==True)
# Load the metadata-labelled data from the silver table, along with the labels inferred from ConvNext:
dataset_name = "stanza_archived_data.Weakly_superv_PoC_dataset_CoA_and_mandates_ConvNext_labelled"
dataset = spark.table(dataset_name)
print(f'Dataset loaded - Pages: {dataset.count()}')
docs_num = dataset.select('doc_id').distinct().count()
print(f'Dataset loaded - Docs: {docs_num}')
# The dataset table does not have the content. Need to load the bronze and join to retrieve it.
# This is just used to visualize the labels inferred from ConvNext. It is not necessary for BERT training, since we use the words, not the pixels.
bronze = spark.table('STANZA_PROD_TRAINING_DATA.IMAGES_BRONZE_PREPROC').select('id','doc_id','page','content')
all_images = bronze.withColumnRenamed("id", "bronze_id").join(dataset, ['doc_id', 'page']).drop('bronze_id')

# COMMAND ----------

# Check ConvNext labels by displaying all pages of a document alongside their ConvNext labels.
# Select content and convnext labels for the doc_id we want to visualize:
doc_id = 225342
doc_pages = all_images.where(F.col('doc_id')==doc_id).orderBy('page')
doc_pages = doc_pages.cache()
images = doc_pages.select('content').rdd.flatMap(lambda x: x).collect()
labels = doc_pages.select('label').rdd.flatMap(lambda x: x).collect()
intents = doc_pages.select('clean_intent').rdd.flatMap(lambda x: x).collect()[0]
print(f'Chosen doc has {len(images)} pages')

# COMMAND ----------

# Call document pages display function:
display_doc_and_labels(images,labels,intents,4,3,30,0.4,0.9)

# COMMAND ----------

# Select from the labelled data only the pages with changeofaddress and mandates:
labelled_to_use = labelled.where( (F.array_contains('intents','changeofaddress')) | (F.array_contains('intents','mandates'))  ).where(F.size('intents')==1)

# COMMAND ----------

print('Labelled data that we are using:')
print(f'Pages: {labelled_to_use.count()}')
num_docs = labelled_to_use.select('doc_id').distinct().count()
print(f'Docs: {num_docs}')

# COMMAND ----------

# Define path to bert model on s3:
from sentence_transformers import SentenceTransformer, util
MODEL_USED = "bert" # Chose between: bert, layoutlmv2, convnext, resnet, vgg
AWS_BUCKET_NAME = "bsl-bnym-aitraining-ait-models"
BASE_MODEL_DIR = f"commons/{MODEL_USED}-base-uncased/"
base_model_path = f"/dbfs/mnt/{AWS_BUCKET_NAME}/{BASE_MODEL_DIR}"

# COMMAND ----------

# Define function to clean pages words extracted with textract:
def clean_text(text):
    
    stop_words = ['in','be','if','a','an','is','are','as','and','on','at','to','or','of','the']

    # Lower case:
    # stemmed = [stemmer.stem(word) for word in text]
    # Remove punctuation:
    no_punct = "".join([char for char in str(text) if char not in string.punctuation]) 
    
    # print(no_punct)
    # # Remove numbers:
    # no_numb = [word for word in no_punct.split() if not word.isnumeric()]
    no_numb = ' '.join(w.lower() for w in no_punct.split() if not any(x.isdigit() for x in w))
    # # Remove stop_words:
    # stop_w_removed = [word for word in no_numb if word not in stop_words]
    # Convert back from string to list:
    # tt = TweetTokenizer()
    # tokenized = tt.tokenize(no_punct)
    # Remove words with 3 characters or less:
    only_long = [word for word in no_numb.split() if len(word)> 3]

    return only_long

# COMMAND ----------

# # Compare sentences before-after cleaning:
# coa_words_cleaned = [clean_text(sentence) for sentence in coa_words]
# mandates_words_cleaned = [clean_text(sentence) for sentence in mandates_words]

# index = 0
# for x in mandates_words[index]:
#     print(x, end=' ')
# print('\n', len(mandates_words[index]))
# print('#####################  C L E A N I N G ##################')
# for x in mandates_words_cleaned[index]:
#     print(x, end=' ')
# print('\n', len(mandates_words_cleaned[index]))

# COMMAND ----------

# Define the function to get the intent and words from the loaded dataset (intent becomes the label):
def get_dataset(df):

    df = df.reset_index()
    
    labels = []
    words = []
    
    for index, row in df.iterrows():
        intent = row['intents'][0]
        sentence = row['words']

        try:
            cleaned_sentence = clean_text(sentence)
        except Exception as e:
            pass
            
        words.append(" ".join(cleaned_sentence))
        labels.append(intent)
    df['words'] = words
    df['label'] = intent
        
    return df[['words','label']]

schema_added = T.StructType([
    T.StructField('words', T.StringType(), True),
    T.StructField('label', T.StringType(), True)
])

# Definte the UDF that calls the function that actually processes the dataframe:
@F.pandas_udf(schema_added, F.PandasUDFType.GROUPED_MAP)
def get_dataset_udf(df):
        
    df = get_dataset(df)
    return df

# Apply the UDF to the dataframe selected from the human-labelled silver table (selected = only labelled as CoA or Mandates):
df_train_val_test = labelled_to_use.groupBy('doc_id').apply(get_dataset_udf)

# COMMAND ----------

# Get labels from dataset dataframe:
labels = labelled_to_use.select('intents', F.explode('intents')).select('col').distinct().rdd.flatMap(lambda x: x).collect()

# Create label2id dictionary:
label2id = {v:k for k,v in enumerate(labels)}

# Create UDF to convert label to id:
udf_label2id = F.udf(lambda row: label2id[row], T.IntegerType())

# Convert labels to ids:
df_train_val_test_final = df_train_val_test.withColumn('id', udf_label2id(F.col('label'))).drop('label').withColumnRenamed('id','label')
df_train_val_test_final.show(2)

# COMMAND ----------

# Import BERT classes
from transformers import BertTokenizer, BertForSequenceClassification

# Create an instance of BERT tokenizer
tokenizer = BertTokenizer.from_pretrained(base_model_path)

# Create a Dataset class for BERT: it takes in input the list of words and it returns the encodings done with the BERT tokenizer,
# which will be the input to the BERT model:
class Dataset(torch.utils.data.Dataset):

    def __init__(self, df):

        # Labels stay labels
        self.labels = [label for label in df['label']]
        # Words become embedded words
        self.words = [tokenizer(words, 
                               padding='max_length', max_length = 512, truncation=True,
                                return_tensors="pt") for words in df['words']]

    def classes(self):
        return self.labels

    def __len__(self):
        return len(self.labels)

    def get_batch_labels(self, idx):
        # Fetch a batch of labels
        return np.array(self.labels[idx])

    def get_batch_texts(self, idx):
        # Fetch a batch of inputs
        return self.words[idx]

    def __getitem__(self, idx):

        batch_texts = self.get_batch_texts(idx)
        batch_y = self.get_batch_labels(idx)

        return batch_texts, batch_y

# COMMAND ----------

# Split dataset in 80-20-20%:
df_train, df_val, df_test = np.split(df_train_val_test_final.toPandas().sample(frac=1, random_state=28), [int(.8*df_train_val_test_final.count()), int(.9*df_train_val_test_final.count())])

print(len(df_train),len(df_val), len(df_test))

# COMMAND ----------

# From Pandas df to Dataset class instances:
train = Dataset(df_train)
val = Dataset(df_val)
test = Dataset(df_test)

# COMMAND ----------

from tqdm import tqdm

# Create function for training loop:
def train_model(base_model, train_dataset, val_dataset, params):

    model = BertForSequenceClassification.from_pretrained(base_model)
    
    train_dataloader = DataLoader(train_dataset, batch_size=params['train_batch_size'], shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)    
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['learn_rate'])
    criterion = torch.nn.CrossEntropyLoss()
    num_epochs = params['num_epochs']

    loss = None
    for epoch in range(num_epochs):
        model.train()
        print("Epoch:", epoch)
        correct = 0
        total = 0
        total_loss = 0
        for batch, label in tqdm(train_dataloader):
            # Get inputs from batch and move them to GPU:
            model_input = batch['input_ids'].squeeze(1).to(device)
            mask = batch['attention_mask'].to(device)
            label = label.to(device)           
            optimizer.zero_grad()
            # forward pass
            outputs = model(model_input, mask)

            loss = criterion(outputs.logits, label.long())
   
            mlflow.log_metric(key='Training loss', value=loss.item(), step=total)
            total_loss += loss.item()

            predicted = outputs.logits.argmax(dim=1)
            # print(f'predicted: {predicted}')
            # print(f'label: {label}')
            # print(f'correct" {correct}')
            # print(f' Ecco: {(predicted == label).sum().item()}' )
            correct += (predicted == label).sum().item()
            total += 1

            loss.backward()
            optimizer.step()
            
            # if total % 25 == 0:
            #     print(f'Train loss: {loss.item()}')
        
        # print(f'total: {total}')
        epoch_loss = total_loss / len(train_dataset)
        mlflow.log_metric(key='Avg. epoch training loss', value=epoch_loss, step=epoch)
        print(f'Avg training Loss after {epoch} epochs: {epoch_loss}') 
        accuracy = correct/ len(train_dataset)
        print(f"Accuracy on training data after {epoch} epochs:", accuracy)
        
        # Validation:
        evaluate_model(model, eval_dataset=val_dataset, batch_size=params['val_batch_size'], val_or_test='val', epoch=epoch)

        print(f'Finished epoch {epoch} out of {num_epochs}')
        
    return model        

# COMMAND ----------

# Create function for evaluation loop:
def evaluate_model(model, eval_dataset, batch_size, val_or_test, epoch=None):

    evaluation_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)
    preds_val = None
    total_loss = 0
    correct = 0
    total = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = torch.nn.CrossEntropyLoss()
    # put model in evaluation mode
    model.eval()
    for batch, label in tqdm(evaluation_dataloader):
        with torch.no_grad():
            # Get inputs from batch and move them to GPU:
            model_input = batch['input_ids'].squeeze(1).to(device)
            mask = batch['attention_mask'].to(device)
            label = label.to(device)         
            # forward pass
            outputs = model(model_input, mask)
            predicted = outputs.logits.argmax(dim=1)
            loss = criterion(outputs.logits, label.long())
            total_loss += loss.item()
            correct += (predicted == label).sum().item()
            total += 1

            # if total % 10 == 0:
            #     print(f'Val/test loss: {loss.item()}')
        
    avg_loss = total_loss / len(eval_dataset)
    accuracy = correct/ len(eval_dataset)
    if val_or_test == 'val':
        mlflow.log_metric(key='Avg. Val loss', value=avg_loss, step=epoch)
        print(f'Avg val loss after {epoch} epochs: {avg_loss}') 
        mlflow.log_metric(key='Validation accuracy', value=accuracy, step=epoch)
        print(f"Accuracy on validation data after {epoch} epochs:", accuracy)
    else:
        print(f'Avg test loss: {avg_loss}') 
        print(f"Accuracy on test data:", accuracy)
        mlflow.log_metric(key='Test accuracy', value=accuracy)

    return 

# COMMAND ----------

# Define training run parameters:
params = {'num_epochs': 1,
          'train_batch_size': 10,
          'val_batch_size': 2,
          'learn_rate': 5e-5}

# COMMAND ----------

torch.cuda.empty_cache()
# Define mlFlow experiment name:
experiment_name = 'bert_weakly_superv_050423'
username = spark.sql("SELECT current_user()").first()['current_user()']
experiment_path = f'/Users/{username}/{experiment_name}'
experiment = mlflow.set_experiment(experiment_path)
mlflow_experiment_id = experiment.experiment_id
curr_time = str(int(time.time()))

# Create mlFlow context manager before starting the training run:
with mlflow.start_run(experiment_id = mlflow_experiment_id, run_name = curr_time) as run:
    params['train_images'] = len(df_train)
    params['val_images'] = len(df_val)
    params['test_images'] = len(df_test)
    # Log training run parameters:
    mlflow.log_params(params)

    base_path = base_model_path
    # Train model:
    model = train_model(base_model_path, train, val, params)
    # Log model:
    mlflow.pytorch.log_model(model, 'bert_mandates_VS_coa')
    # Log labels dict:
    mlflow.log_dict(label2id, "label2id.json")
    # Test model (call evaluation loop on test set):
    evaluate_model(model, eval_dataset=test, batch_size=params['val_batch_size'], val_or_test='test')

# COMMAND ----------

# MAGIC %md
# MAGIC ### Attempt to find similarities among document words only by embedding them and computing cosine similarity (commented as not used)

# COMMAND ----------

# #Compute embedding for both lists
# model = SentenceTransformer(model_name_or_path=base_model_path)
# embeddings1 = model.encode(coa_words_cleaned[2], convert_to_tensor=True)
# embeddings2 = model.encode(mandates_words_cleaned[100], convert_to_tensor=True)
# # The embeddings are torh tensor of dimensions: N x 768, where N is the number of sentences (pages in our case) we have fed. Basically each row is the encoding of one page.
# # We average over the columns, to have one average embedding for each intent:
# coa_embed = torch.mean(embeddings1,-2)
# mand_embed = torch.mean(embeddings2,-2)
# # These two have dimension 1 x 768.

# #Compute cosine-similarities
# cosine_scores = util.cos_sim(coa_embed, mand_embed)

# #Output the pairs with their score
# print("Changeofaddress sentence \t\t Mandates sentence \t\t Score: {:.4f}".format(cosine_scores.item()))

# COMMAND ----------

# # Two lists of sentences
# sentences1 = ['Further to recent correspondence by email, I write to confirm the change of address with immediate effect, as follows',
#              'heath common heath chesterfield derbyshire bny mellon fund managers limited client service centre po box darlington november',
#              'The new movie is awesome']

# sentences2 = ['The dog plays in the garden',
#               'A woman watches TV',
#               'The new movie is superb']
              

# #Compute embedding for both lists
# embeddings1 = model.encode(sentences1, convert_to_tensor=True)
# embeddings2 = model.encode(sentences2, convert_to_tensor=True)

# #Compute cosine-similarities
# cosine_scores = util.cos_sim(embeddings1, embeddings2)

# #Output the pairs with their score
# for i in range(len(sentences1)):
#     print("{} \t\t {} \t\t Score: {:.4f}".format(sentences1[i], sentences2[i], cosine_scores[i][i]))
