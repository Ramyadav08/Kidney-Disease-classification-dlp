import os
import tensorflow as tf
from src.cnnClassifier import logger
from zipfile import ZipFile
from urllib import request
import time
from pathlib import Path
from src.cnnClassifier.entities.congit_entity import TrainingConfig





class Train_Model:
    def __init__(self, config: TrainingConfig):
        self.config = config
        
        
    def get_base_model(self):
        self.model= tf.keras.models.load_model(self.config.updated_base_model_path, compile=False)
        # compile again so the optimizer is built for the loaded layers
        self.model.compile(
            optimizer=tf.keras.optimizers.SGD(learning_rate=self.config.params_learning_rate),
            loss=tf.keras.losses.CategoricalCrossentropy(),
            metrics=["accuracy"]
        )

    def train_valid_generator(self):

        datagenerator_kwargs = dict(
            preprocessing_function=tf.keras.applications.vgg16.preprocess_input,
            validation_split=0.20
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

        if self.config.params_is_augmentation:
            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                rotation_range=40,
                horizontal_flip=True,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                **datagenerator_kwargs
            )
        else:
            train_datagenerator = valid_datagenerator

        self.train_generator = train_datagenerator.flow_from_directory(
            directory=self.config.training_data,
            subset="training",
            shuffle=True,
            **dataflow_kwargs
        )
        
    @staticmethod
    def save_model(path:Path , model: tf.keras.Model):
        model.save(path)

    def train(self):
        self.steps_per_epoch = self.train_generator.samples // self.train_generator.batch_size
        self.validation_steps = self.valid_generator.samples // self.valid_generator.batch_size

        # give the rarer class (Tumor) more weight so it is not ignored
        labels = self.train_generator.classes
        class_weight = {
            i: len(labels) / (self.train_generator.num_classes * (labels == i).sum())
            for i in range(self.train_generator.num_classes)
        }
        logger.info(f"class weights: {class_weight}")

        self.model.fit(
            self.train_generator,
            epochs=self.config.params_epochs,
            steps_per_epoch=self.steps_per_epoch,
            validation_steps=self.validation_steps,
            validation_data=self.valid_generator,
            class_weight=class_weight,
            
        )

        self.save_model(
            path=self.config.trained_model_path,
            model=self.model
        )