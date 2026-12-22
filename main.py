from src.cnnClassifier import logger
from src.cnnClassifier.pipelines.data_ingestion_pipeline import DataIngestionPipeline
from src.cnnClassifier.pipelines.prepare_base_model_pipeline import PrePreBaseModelPipeline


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