import os 
import logging
from pathlib import Path

#logging string

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s]: %(levelname)s: %(message)s"
)


project_name="cnnClassifier"


list_of_files=[
    ".github/workflows/.gitkeep",
    f"src/{project_name}/__init__.py",
    f"src/{project_name}/components/__init__.py",
    f"src/{project_name}/utils/__init__.py",
    f"src/{project_name}/utils/common.py",
    f"src/{project_name}/config/__init__.py",
    f"src/{project_name}/config/configuration.py",
    f"src/{project_name}/pipelines/__init__.py",
    f"src/{project_name}/entities/__init__.py",
    f"src/{project_name}/constants/__init__.py",
    "config/config.yaml",
    "params.yaml",
    "dvc.yaml",
    "requirements.txt",
    "main.py",
    "Dockerfile",
    ".dockerignore",
    "setup.py",
    "research/research.ipynb",
    "templates/index.html"
]


for filepath in list_of_files:
    filepath=Path(filepath)
    filedir,filename=os.path.split(filepath)
    
    if filedir !="":
        os.makedirs(filedir,exist_ok=True)
        logging.info(f"Creating directory: {filedir} for file: {filename}")
    if (not os.path.exists(filepath)) or (os.path.getsize(filepath)==0):
        logging.info(f"Creating file: {filepath}")
        with open(filepath,'w') as fp:
            pass
    else:
        logging.info(f"File already exists: {filepath}, skipping creation.")
    