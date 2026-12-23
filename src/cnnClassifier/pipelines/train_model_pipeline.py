from src.cnnClassifier.config.configuration import ConfigurationManager
from src.cnnClassifier.components.train_model import Train_Model
from src.cnnClassifier import logger

STAGE_NAME="Training Model"

class Training_Model_Pipeline:
    def __init__(self):
        pass
    def initiate_Train_model(self):
        config = ConfigurationManager()
        training = Train_Model(config=config.get_training_config())
        training.get_base_model()
        training.train_valid_generator()
        training.train()
        
if __name__=="__main__":
    try:
        logger.info(f">>>>>> {STAGE_NAME} started <<<<<")
        obj=Training_Model_Pipeline()
        obj.initiate_Train_model()
        logger.info(f">>>>>> {STAGE_NAME} completed <<<<<\n\nx==========x")
    except Exception as e:
        raise e