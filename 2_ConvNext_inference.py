# Databricks notebook source
"""About this notebook: This notebook applies convNext Image classifier to data to classify images into useful,
blank, dark, TandC, cover which are default class label and would be used to filter images before sending for
textract processing """
import json
from transformers import ConvNextFeatureExtractor
import pyspark.sql.functions as F
from delta.tables import DeltaTable
from mlutils.commons.config_utils import parse_config, get_config
from helper import filter_classification_udf
import convNext

base_model_path = "/dbfs/Users/dfassina@bravurasolutions.com/convnext_030323_feat_extr_3classes/models/epoch-10-model"
label2id_path = "/dbfs/encodings/convnext/label2id-encodings_convnext_030323_feat_extr_3classes.json"
# print(base_model_path)
delta_table = "stanza_archived_data.Weakly_superv_PoC_dataset_CoA_and_mandates"
dataset = spark.table(delta_table)
print(dataset.count())

# The dataset table does not have the content. Need to load the bronze and join to retrieve it:
bronze = spark.table('STANZA_PROD_TRAINING_DATA.IMAGES_BRONZE_PREPROC').select('id','doc_id','page','content')
all_images = bronze.withColumnRenamed("id", "bronze_id").join(dataset, ['doc_id', 'page']).drop('bronze_id')

# Using ConvNextFeatureExtractor for preparing input for convNext model
feature_extractor = ConvNextFeatureExtractor(apply_ocr=False)
convNext_obj = convNext.convNextUtils(feature_extractor)
model = convNext_obj.load(base_model_path)
with open(label2id_path, "r", encoding="utf8") as f:
    label2id = json.loads(f.read())
id2label = {v: k for k, v in label2id.items()}

print(all_images.count())

# COMMAND ----------

all_images = all_images.withColumn('label',
                                             filter_classification_udf(convNext_obj, model, id2label)(F.col('content')))

# COMMAND ----------

grouped_images_by_pclass = all_images.groupBy("label").count()
grouped_images_by_pclass.show()

# COMMAND ----------

# Sanity check that the label column has been added:
old_one = spark.table(delta_table)
old_one.show(1)
all_images.show(1)

# COMMAND ----------

# Now we drop the content and we save the new df with the label column predicted by ConvNext:
table_name = delta_table + '_ConvNext_labelled'
all_images.drop('content').write.format("delta").saveAsTable(table_name)
