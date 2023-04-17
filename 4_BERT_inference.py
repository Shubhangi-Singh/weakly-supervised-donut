# Databricks notebook source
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

"""About this notebook: This notebook applies BERT text classifier to data to classify pages into change of address or 
mandates as part of the proof of concept on weakly supervision in oder to improve the metadata labels """
import io
import json
from transformers import BertTokenizer
import pyspark.sql.functions as F
import pyspark.sql.types as T
from delta.tables import DeltaTable
import matplotlib.pyplot as plt
from PIL import Image, ImageSequence
from mlutils.commons.config_utils import parse_config, get_config
from helper_bert import get_dataset_udf, text_classification_udf
import bert

trained_model_path = "runs:/d92198184e624011b436704f09fabf8c/bert_mandates_VS_coa"
label2id_path = "/dbfs/databricks/mlflow-tracking/3695556227045531/d92198184e624011b436704f09fabf8c/artifacts/label2id.json"

# The dataset table does not have the content. Need to load the bronze and join to retrieve it:
bronze = spark.table('STANZA_PROD_TRAINING_DATA.IMAGES_BRONZE_PREPROC').select('id','doc_id','page','content')

delta_table = "stanza_archived_data.Weakly_superv_PoC_dataset_CoA_and_mandates_ConvNext_labelled"
dataset = spark.table(delta_table)

# COMMAND ----------

dataset.count()

# COMMAND ----------

#Display doc_ids:
dataset.show(20)

# COMMAND ----------

# Chose one doc_id:
doc_id = 196438
# Select pages belonging to chosen document:
doc_pages = dataset.where(F.col('doc_id')==doc_id).orderBy('page')
print(f'Chosen doc has {doc_pages.count()} pages')
doc_pages.groupBy('label').count().show()
# Perform BERT inference only on the document pages labelled as intent by convnext:
data_actual = doc_pages.where( F.col('label')=='intent' )
print(f'BERT inference will be performed on the {data_actual.count()} intent pages')

# Using BERT tokenizer for preparing input for BERT model
base_model_path = f"/dbfs/mnt/bsl-bnym-aitraining-ait-models/commons/bert-base-uncased/"
tokenizer = BertTokenizer.from_pretrained(base_model_path)
BERT_obj = bert.BERTutils(tokenizer)
model = BERT_obj.load(trained_model_path)

# Instead of the feature extractor, we need to do the words cleaning first:
data = data_actual.groupBy('doc_id').apply(get_dataset_udf) 

# This stays the same:
# with open(label2id_path, "r", encoding="utf8") as f:
#     label2id = json.loads(f.read())
# id2label = {v: k for k, v in label2id.items()}
labels = ['mandates','changeofaddress']
label2id = {v:k for k,v in enumerate(labels)}
id2label = {v: k for k, v in label2id.items()}

# COMMAND ----------

classified_data = data.withColumn('intent', text_classification_udf(BERT_obj, model, id2label)(F.col('words')))

# COMMAND ----------

labels = doc_pages.select('label').rdd.flatMap(lambda x: x).collect()
true_intent_labels = classified_data.select('intent').rdd.flatMap(lambda x: x).collect()
# labels are still the ConvNext lables: we have to substitute "intent" with the intent predicted from BERT
c = 0
for i in range(len(labels)):
    if labels[i] == 'intent':
        labels[i] = true_intent_labels[c]
        c += 1    
# Just collect the intent array (always ['changeofaddress','mandates'] for now)
intents = doc_pages.select('clean_intent').rdd.flatMap(lambda x: x).collect()[0]

# Join with bronze to get the content, necessary for visualization:
to_display = doc_pages.join( bronze.withColumnRenamed("id", "bronze_id"), ['doc_id', 'page'] ) .drop('bronze_id').orderBy('page')
# Collect the content: 
print('Retrieving pages image content... (It takes 3-4 minutes, depending on the number of doc pages)')
images = to_display.select('content').rdd.flatMap(lambda x: x).collect()

# COMMAND ----------

labels

# COMMAND ----------

true_intent_labels

# COMMAND ----------

# Call display function:
display_doc_and_labels(images,labels,intents,3,3,30,0.4,0.9)
