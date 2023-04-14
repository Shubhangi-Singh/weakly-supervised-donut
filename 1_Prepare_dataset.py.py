# Databricks notebook source
# MAGIC %sql
# MAGIC CLEAR cache

# COMMAND ----------

import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pyspark.sql.functions as F
import pyspark.sql.types as T
from pyspark.sql.window import Window
from mlutils.commons.config_utils import parse_config, get_config
from spark_df_utils import count_human_labels, page_wise_intent_distribution, doc_wise_intent_distribution, number_of_single_and_multi_intent_pages, sampling_table, display_intent_combinations, number_of_single_and_multi_intent_docs

# COMMAND ----------

# Load silver table: 
database = 'STANZA_PROD_TRAINING_DATA'
silver_location = database + "." + "IMAGES_SILVER_LABELLED"
bronze_location = database + "." + "IMAGES_BRONZE_PREPROC"
silver = spark.table(silver_location).drop('version','bboxes','entities','is_job_started','is_missing_data','raw_labelling_output','is_skipped','labelling_job_name')
bronze = spark.table(bronze_location).select('id','doc_id','page','default_intent')

# COMMAND ----------

# Clean modified bronze table default_intent column from amldocuments repetitions:
@F.pandas_udf(T.ArrayType(T.StringType()))
def clean_amldocs_reps(default_intents:pd.Series) -> (list):

    intents = default_intents.to_numpy()
    new_intents = []
    for i in range(len(intents)):
        if 'amldocuments' in intents[i]:
            new_intents.append( list(set(intents[i])) )
        else:
            new_intents.append(intents[i])

    return new_intents[0]

w = Window.partitionBy('default_intent').orderBy('id').rowsBetween(Window.currentRow, Window.currentRow)
bronze_cleaned = bronze.withColumn('clean_intent', clean_amldocs_reps('default_intent').over(w)).drop('default_intent')

# COMMAND ----------

count_human_labels(silver,'Percentage of pages human-labelled pages in silver table','',False)

# COMMAND ----------

# Dividing silver table in two tables: one with the not yet labelled data, one with the data labelled so far
labelled = silver.filter(silver.is_labelling_success==True)
metadata = silver.where( (F.col('is_labelling_success').isNull()) | (F.col('is_labelling_success')==False) & (F.size('bboxes') > 0) )

# COMMAND ----------

# Sanity check:
doc_num = metadata.select('doc_id').distinct().count()
print(f'Metadata table - Pages: {metadata.count()}, Docs: {doc_num}')
doc_num = labelled.select('doc_id').distinct().count()
print(f'Labelled table - Pages: {labelled.count()}, Docs: {doc_num}')

# COMMAND ----------

# Join with bronze table to have default_intents for not labelled data:
metadata = bronze_cleaned.withColumnRenamed("id", "bronze_id").join(metadata, ['doc_id', 'page']).drop('bronze_id','is_labelling_success','same_intent','intents_map','intents')
metadata = metadata.cache()

# COMMAND ----------

# Run statistics like intent distributions and the number of intents per page
intent_column_name = 'clean_intent'
fig_size = [8, 6]
title = 'Page-wise intent distribution on silver-metadata (Not labelled)'
save_path = ''
page_wise_intent_distribution(metadata,intent_column_name,title,fig_size,save_path)
number_of_single_and_multi_intent_pages(metadata,intent_column_name,save_path)

# COMMAND ----------

# MAGIC %md
# MAGIC ## This part of the notebook prepares a dataset to improve its metadata labels, by sampling a desired number of pages from the not-yet-human-labelled part of the silver table:
# MAGIC ### (Drawback: documents are broken up, i.e. not all pages from a document could be considered. Normally fine for training, but not ideal here where we want to clean up the metadata labels)

# COMMAND ----------

# # Sample a uniform distribution from the metadata table to run ConvNext inference
# sample_col_n = 'clean_intent'
# samp_thresh = 1000
# metadata_sampled = sampling_table(metadata,sample_col_n,samp_thresh)

# COMMAND ----------

# print(f'Sampled pages: {metadata_sampled.count()}')
# docs_num = metadata_sampled.select('doc_id').distinct().count()
# print(f'Sampled docs: {docs_num}')

# COMMAND ----------

# title = 'Page-wise intent distribution on sampled table'
# intent_column_name = 'Intents'
# page_wise_intent_distribution(metadata_sampled,intent_column_name,title,fig_size,save_path)
# title = 'Doc-wise intent distribution on sampled table'
# doc_wise_intent_distribution(metadata_sampled,intent_column_name,title,fig_size,save_path)
# number_of_single_and_multi_intent_pages(metadata_sampled,intent_column_name,save_path)

# COMMAND ----------

# # Re-join with silver table: 
# considering_all_docIDs = metadata.join(metadata_sampled.select('doc_id').distinct(),'doc_id')

# COMMAND ----------

# print(f'Re-joined pages: {considering_all_docIDs.count()}')
# docs_num = considering_all_docIDs.select('doc_id').distinct().count()
# print(f'Re-joined docs: {docs_num}')

# COMMAND ----------

# title = 'Page-wise intent distribution on re-joined table'
# intent_column_name = 'clean_intent'
# page_wise_intent_distribution(considering_all_docIDs,intent_column_name,title,fig_size,save_path)
# title = 'Doc-wise intent distribution on re-joined table'
# doc_wise_intent_distribution(considering_all_docIDs,intent_column_name,title,fig_size,save_path)
# number_of_single_and_multi_intent_pages(considering_all_docIDs,intent_column_name,save_path)

# COMMAND ----------

# # Join again with bronze table because we are missing the content (needed for convNext)
# bronze = spark.table(bronze_location).select('doc_id','page','content')
# metadata = bronze.select('doc_id','page','content').join(metadata_sampled, ['doc_id', 'page']).drop('Count','sampling_perc')
# metadata.show(2)

# Commented: saving the delta table with the content requires way more time. More efficient to save it without and join with bronze table to retrieve the content in notebook "2_ConvNext_inference".

# COMMAND ----------

# MAGIC %md 
# MAGIC ## In this part of the notebook we prepare a dataset to improve its metadata labels, by just randomly selecting 1000 single-intent document and 1000 multi-intent documents.
# MAGIC ### As first PoC, we do not need many documents. We will use all the documents already labelled by the labellers to train BERT or to have embeddings to find similarities against. The documents selected here are just for inference, to test this weakly supervised strategy. If it works, we can come back and select more documents.

# COMMAND ----------

# Display how many documents we have per number of intents. Based on this we can decide how many to consider.
number_of_single_and_multi_intent_docs(metadata,intent_column_name,save_path)

# COMMAND ----------

number_of_single_and_multi_intent_docs(labelled,'intents',save_path)

# COMMAND ----------

# For a first PoC, let's go for 500 single-intent, 500 2-intent and 500 3-intent docs:
max_num_of_intents_to_consider = 3 # Only have 11 4-intent docs, we do not consider them:
num_of_docs_per_intent_numb = [0, 500, 500, 500]  # Change here to tune the number of document we want to select for each intent number (0 because 0-intent docs do not exist)

# COMMAND ----------

emp_RDD = spark.sparkContext.emptyRDD()
dataset_to_save = spark.createDataFrame(data=emp_RDD,
                                    schema=metadata.schema)
for i in np.linspace(1,max_num_of_intents_to_consider,max_num_of_intents_to_consider, dtype=int):
    tmp = metadata.where( F.size(intent_column_name) == int(i) ).select('doc_id').distinct().limit(num_of_docs_per_intent_numb[i])
    lol = metadata.join(tmp,'doc_id')
    dataset_to_save = dataset_to_save.unionByName(lol)     
# Sanity check:
number_of_single_and_multi_intent_docs(dataset_to_save,intent_column_name,save_path)

# COMMAND ----------

print(f'Pages: {dataset_to_save.count()}')
num_docs = sum(num_of_docs_per_intent_numb)
print(f'Docs: {num_docs}')

# COMMAND ----------

# MAGIC %md
# MAGIC ### Third approach: selecting from the metadata-labelled data same intents than in human-labelled ones (otherwise BERT training is useless):

# COMMAND ----------

# Check what intents have been labelled the most by the labellers:
page_wise_intent_distribution(labelled,'intents','page-wise intents in human-labelled data',[8,7],'')
display_intent_combinations(labelled,'intents','intent combinations in human-labelled data',[8,7],'',1)

# COMMAND ----------

# MAGIC %md
# MAGIC ### The labellers have basically only labelled single-intent documents. The most present intents are:
# MAGIC * authroityforinformation
# MAGIC * goneaways
# MAGIC * mandates 
# MAGIC * changeofaddress
# MAGIC * riamrend
# MAGIC * valuationrequest 
# MAGIC * removetheagent

# COMMAND ----------

intent_column_name = 'clean_intent'
# Let's select from the metadata-lables the docs which contain the intents mentioend above:
metadata_less_intents = metadata.where( (F.array_contains(intent_column_name,'mandates')) | (F.array_contains(intent_column_name,'changeofaddress')) | (F.array_contains(intent_column_name,'riamend')) | (F.array_contains(intent_column_name,'ninoanddobchanges'))  )

# COMMAND ----------

# Let's keep only the multi intentd documents, because there is no immediate need for label cleaning if there is only one label.
metadata_final = metadata_less_intents.where(F.size(intent_column_name)>1)

# COMMAND ----------

page_wise_intent_distribution(metadata_final,intent_column_name,'page-wise intents in metadata sampled',[8,7],'')
display_intent_combinations(metadata_final,intent_column_name,'intent combinations in metadata sampled data',[8,7],'',1)

# COMMAND ----------

# Based on the distribtion above, to keep it simple, we can just consider the documents with the combination [changeofaddress, mandates]
dataset_to_save = metadata_final.where( (F.array_contains(intent_column_name,'mandates')) & (F.array_contains(intent_column_name,'changeofaddress')) ).where(F.size(intent_column_name)==2)

# COMMAND ----------

display_intent_combinations(dataset_to_save,intent_column_name,'intent combinations in dataframe to save',[5,4],'',1)

# COMMAND ----------

number_of_single_and_multi_intent_docs(dataset_to_save,intent_column_name,'')

# COMMAND ----------

print(f'Pages: {dataset_to_save.count()}')
num_docs = dataset_to_save.select('doc_id').distinct().count()
print(f'Docs: {num_docs}')

# COMMAND ----------

# Write the data to a delta table:
# num_docs = sum(num_of_docs_per_intent_numb)
table_name = f'stanza_archived_data.Weakly_superv_PoC_dataset_CoA_and_mandates'
dataset_to_save.write.format("delta").saveAsTable(table_name)
