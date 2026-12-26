import tensorflow as tf      
from pathlib import Path
import mlflow
import mlflow.keras
from urllib.parse import urlparse
from sklearn.metrics import precision_recall_fscore_support
from src.cnnClassifier import logger
from src.cnnClassifier.utils.common import create_directories,read_yaml,save_json
from src.cnnClassifier.entities.congit_entity import DataModelEvaluationConfig




class Model_Evaluation:
    def __init__(self, config: DataModelEvaluationConfig):
        self.config = config
        
    def Eval_valid_generator(self):

        datagenerator_kwargs = dict(
            preprocessing_function=tf.keras.applications.vgg16.preprocess_input,
            validation_split=0.20   # same split as training
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear"
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.training_data,
            subset="validation",
            shuffle=False,
            **dataflow_kwargs
        )

    @staticmethod
    def save_model(path:Path , model: tf.keras.Model):
        model.save(path)
        
        
        
    def evaluate_models(self):
        self.model = tf.keras.models.load_model(self.config.model_path, compile=False)
        self.model.compile(
            loss=tf.keras.losses.CategoricalCrossentropy(),
            metrics=["accuracy"]
        )
        self.Eval_valid_generator()
        loss, accuracy = self.model.evaluate(self.valid_generator)

        # precision and recall for the Tumor class
        self.valid_generator.reset()
        predicted = self.model.predict(self.valid_generator).argmax(axis=1)
        actual = self.valid_generator.classes
        tumor = self.valid_generator.class_indices["Tumor"]
        precision, recall, _, _ = precision_recall_fscore_support(
            actual, predicted, labels=[tumor], zero_division=0
        )

        self.score = {
            "loss": float(loss),
            "accuracy": float(accuracy),
            "tumor_precision": float(precision[0]),
            "tumor_recall": float(recall[0])
        }

    def save_score(self):
        save_json(path=Path('score.json'), data=self.score)

    def log_into_mlflow(self):
        mlflow.set_tracking_uri(self.config.mlflow_uri)
        mlflow.set_experiment("kidney-disease-classification")
        tracking_uri_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        with mlflow.start_run():
            mlflow.log_params(dict(self.config.all_params))
            mlflow.log_metrics(self.score)
            if tracking_uri_type_store != 'file':
                mlflow.keras.log_model(self.model, name="model", registered_model_name="VGG16Model")
            else:
                mlflow.keras.log_model(self.model, name="model")
