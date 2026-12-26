from src.cnnClassifier import logger
from src.cnnClassifier.pipelines.data_ingestion_pipeline import DataIngestionPipeline
from src.cnnClassifier.pipelines.prepare_base_model_pipeline import PrePreBaseModelPipeline
from src.cnnClassifier.pipelines.train_model_pipeline import Training_Model_Pipeline
from src.cnnClassifier.pipelines.evaluation_model_pipeline import Evaluation_Model_Pipeline


STAGE_NAME="Data Ingestion Stage"

try:
    logger.info(f">>>>>> {STAGE_NAME} started <<<<<")
    data_ingestion=DataIngestionPipeline()
    data_ingestion.initiate_data_ingestion()
    logger.info(f">>>>>> {STAGE_NAME} completed <<<<<\n\nx==========x")   
except Exception as e:
    logger.exception(e)
    raise e



STAGE_NAME="Prepare Base Model"

try:
    logger.info(f">>>>>> {STAGE_NAME} started <<<<<")
    PBaseModel=PrePreBaseModelPipeline()
    PBaseModel.initiate_base_model()
    logger.info(f">>>>>> {STAGE_NAME} completed <<<<<\n\nx==========x")   
except Exception as e:
    logger.exception(e)
    raise e



STAGE_NAME="Training Model"

try:
    logger.info(f">>>>>> {STAGE_NAME} started <<<<<")
    PBaseModel=Training_Model_Pipeline()
    PBaseModel.initiate_Train_model()
    logger.info(f">>>>>> {STAGE_NAME} completed <<<<<\n\nx==========x")   
except Exception as e:
    logger.exception(e)
    raise e



STAGE_NAME="Model Evaluation"

try:
    logger.info(f">>>>>> {STAGE_NAME} started <<<<<")
    model_evaluation=Evaluation_Model_Pipeline()
    model_evaluation.initiate_model_evaluation()
    logger.info(f">>>>>> {STAGE_NAME} completed <<<<<\n\nx==========x")   
except Exception as e:
    logger.exception(e)
    raise e
