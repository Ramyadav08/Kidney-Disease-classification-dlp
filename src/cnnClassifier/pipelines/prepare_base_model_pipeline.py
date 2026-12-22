from src.cnnClassifier.config.configuration import ConfigurationManager
from src.cnnClassifier.components.prepare_base_model import Prepare_Base_Model
from src.cnnClassifier import logger

STAGE_NAME="PrePare Base Model"

class PrePreBaseModelPipeline:
    def __init__(self):
        pass
    def initiate_base_model(self):
        config=ConfigurationManager()
        prepare_base_model = Prepare_Base_Model(config=config.get_prepare_base_model_config())
        prepare_base_model.get_base_model()
        prepare_base_model.update_base_model()
        
if __name__=="__main__":
    try:
        logger.info(f">>>>>> {STAGE_NAME} started <<<<<")
        obj=PrePreBaseModelPipeline()
        obj.initiate_base_model()
        logger.info(f">>>>>> {STAGE_NAME} completed <<<<<\n\nx==========x")
    except Exception as e:
        raise e