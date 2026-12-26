from dotenv import load_dotenv
from src.cnnClassifier.config.configuration import ConfigurationManager
from src.cnnClassifier.components.evaluation_model import Model_Evaluation
from src.cnnClassifier import logger

STAGE_NAME="Model Evaluation"

class Evaluation_Model_Pipeline:
    def __init__(self):
        pass
    def initiate_model_evaluation(self):
        # MLflow username and token are read from .env (not committed)
        load_dotenv()
        config = ConfigurationManager()
        evaluation = Model_Evaluation(config=config.get_evulation_config())
        evaluation.evaluate_models()
        evaluation.save_score()
        evaluation.log_into_mlflow()

if __name__=="__main__":
    try:
        logger.info(f">>>>>> {STAGE_NAME} started <<<<<")
        obj=Evaluation_Model_Pipeline()
        obj.initiate_model_evaluation()
        logger.info(f">>>>>> {STAGE_NAME} completed <<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
