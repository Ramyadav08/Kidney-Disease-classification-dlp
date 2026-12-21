import os
import gdown
from src.cnnClassifier import logger
import zipfile
from src.cnnClassifier.entities.congit_entity import (DataIngestionConfig)



class DataIngestion:
    def __init__(self,config=DataIngestionConfig):
        self.config=config
    # downloading the zip file
    def download_file(self):
        if not os.path.exists(self.config.local_data_file):
            # Drive /view links return an HTML page; gdown fetches the real file
            file_id=self.config.source_URL.split("/d/")[1].split("/")[0]
            gdown.download(f"https://drive.google.com/uc?id={file_id}",str(self.config.local_data_file),quiet=False)
            logger.info(f"{self.config.local_data_file} downloaded from Google Drive")
        else:
            logger.info(f"file already exists")
            
    def extract_zip_file(self):
        unzip_path=self.config.unzip_dir
        os.makedirs(unzip_path,exist_ok=True)
        with zipfile.ZipFile(self.config.local_data_file,'r') as zip_ref:
            zip_ref.extractall(unzip_path)