import json
import io
import numpy as np
import pandas as pd
import pyspark.sql.functions as F
import pyspark.sql.types as T
from bert import get_dataset

schema_added = T.StructType([
    T.StructField('words', T.StringType(), True)
])

@F.pandas_udf(schema_added, F.PandasUDFType.GROUPED_MAP)
def get_dataset_udf(df):
        
    df = get_dataset(df)
    return df

def text_classification_udf(BERT_obj, model, id2label):
    """
    classify words from each page

    :param BERT_obj: BERTutils instance
    :param model: BERT model
    :param id2label: id to label conversion

    return : Row objects with predicted class from BERT text classifier model
    """

    @F.pandas_udf(T.StringType())
    def classify_text_udf(words_series: pd.Series) -> pd.Series:
        predicted_filter_series = words_series.apply(lambda row: classify_text(BERT_obj, model, id2label, row))
        return predicted_filter_series

    return classify_text_udf


def classify_text(BERT_obj, model, id2label, words):
    """
    Classify images using BERT Model
    """
    encoding = BERT_obj.encode(words)
    predictions = json.loads(BERT_obj.predict(model, encoding))
    label_id = predictions['predictions'][0]
    predicted_class = id2label[label_id]
    return predicted_class