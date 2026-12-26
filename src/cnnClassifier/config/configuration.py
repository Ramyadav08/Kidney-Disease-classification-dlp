from src.cnnClassifier.utils.common import create_directories,read_yaml,save_json
from src.cnnClassifier.constants import *
from src.cnnClassifier.entities.congit_entity import (DataIngestionConfig,BaseModelConfig,TrainingConfig,DataModelEvaluationConfig)




class ConfigurationManager:
    def __init__(self,config_filepath=CONFIG_FILE_PATH,params_filepath=PARAMS_FILE_PATH):
        self.config=read_yaml(config_filepath)
        self.params=read_yaml(params_filepath)

        
        create_directories([self.config.artifacts_root])
        
    def get_data_ingestion_config(self)->DataIngestionConfig:
        config=self.config.data_ingestion
        create_directories([config.root_dir])
        
        data_ingestion_config=DataIngestionConfig(
            root_dir=config.root_dir,
            source_URL=config.source_URL,
            local_data_file=config.local_data_file,
            unzip_dir=config.unzip_dir
        )
        return data_ingestion_config
    
    def get_prepare_base_model_config(self)->BaseModelConfig:
        config=self.config.preprare_base_model
        create_directories([config.root_dir])
        
        base_model_config=BaseModelConfig(
            root_dir=Path(config.root_dir),
            base_model_path=Path(config.base_model_path),
            updated_base_model_path=Path(config.updated_base_model_path),
            params_image_size=self.params.IMAGE_SIZE,
            params_learning_rate=self.params.LEARNING_RATE,
            params_include_top=self.params.INCLUDE_TOP,
            params_weights=self.params.WEIGHTS,
            params_classes=self.params.CLASSES
        )
        return base_model_config
    
    
    def get_training_config(self)->TrainingConfig:
        config=self.config.training
        create_directories([config.root_dir])
        
        training_model_config=TrainingConfig(
            root_dir=Path(config.root_dir),
            trained_model_path=Path(config.trained_model_path),
            updated_base_model_path=Path(self.config.preprare_base_model.updated_base_model_path),
            training_data=Path(self.config.data_ingestion.unzip_dir) / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone",
            params_epochs=self.params.EPOCHS,
            params_batch_size=self.params.BATCH_SIZE,
            params_is_augmentation=self.params.AUGMENTATION,
            params_image_size=self.params.IMAGE_SIZE,
            params_learning_rate=self.params.LEARNING_RATE
        )
        return training_model_config
    
    
    def get_evulation_config(self)->DataModelEvaluationConfig:
        config=self.config.training
        create_directories([config.root_dir])
        
        evulation_model_config=DataModelEvaluationConfig(
            model_path=Path(config.trained_model_path),
            training_data=Path(self.config.data_ingestion.unzip_dir) / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone",
            params_batch_size=self.params.BATCH_SIZE,
            params_image_size=self.params.IMAGE_SIZE,
            mlflow_uri= "https://dagshub.com/ramrekhayadav64/Kidney-Disease-classification-dlp.mlflow",
            all_params=self.params
        )
        return evulation_model_config
    
    
    
    
    
