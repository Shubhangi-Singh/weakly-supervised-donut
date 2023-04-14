# This file provides utility functions required by ConvNext model.
import json
from transformers import AutoModelForImageClassification

class convNextUtils:
    """
    Utility class for ConvNext Model
    """
    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor

    def load(self, path):
        """
        :param path: Path to directory containing pytorch ConvNext model files (pytorch_model.bin and config.json)
        :returns: convNext model
        """
        model = AutoModelForImageClassification.from_pretrained(path, ignore_mismatched_sizes=True)
        return model

    def predict(self, model, encoding):
        """
        Return model predictions for input encoding using input model

        :param model: convNext trained model
        :param encoding: Encoded image input with encoding extracted by
                         ConvNextFeatureExtractor
        :returns: Prediction for the task
        """
        image_pixels = encoding["pixel_values"]
        outputs = model(pixel_values=image_pixels)
        predictions = outputs.logits.argmax(-1)
        return json.dumps({'predictions': predictions.tolist()})

    def encode(self, image):
        """
        Generates encoding input for convNext using ConvNextFeatureExtractor Processor
        :param image: A ndarray Image of document
        :returns: Encoded input for convNext model
        """
        encoding = self.feature_extractor(image, return_tensors="pt")
        return encoding
