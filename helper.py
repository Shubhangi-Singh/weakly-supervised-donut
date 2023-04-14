import json
import io
from PIL import Image
import numpy as np
import pandas as pd
import pyspark.sql.functions as F
import pyspark.sql.types as T


def filter_classification_udf(convNext_obj, model, id2label):
    """
    classify each image - useful, cover, blank, dark, TandC

    :param convNext_obj: convNextUtils instance
    :param model: convNext model
    :param id2label: id to label conversion

    return : Row objects with predicted filter from image classifier model
    """

    @F.pandas_udf(T.StringType())
    def filter_images_udf(content_series: pd.Series) -> pd.Series:
        predicted_filter_series = content_series.apply(lambda row: filter_images(convNext_obj, model, id2label, row))
        return predicted_filter_series

    return filter_images_udf


def filter_images(convNext_obj, model, id2label, content):
    """
    Classify images using convNext Model
    """
    image = Image.open(io.BytesIO(content)).convert("RGB")
    encoding = convNext_obj.encode(np.array(image))
    predictions = json.loads(convNext_obj.predict(model, encoding))
    label_id = predictions['predictions'][0]
    predicted_filter = id2label[label_id]
    return predicted_filter