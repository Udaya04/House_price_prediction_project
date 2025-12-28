import os
import sys
from src.exception import CustomException
from sklearn.model_selection import train_test_split
from src.logger import logging
from dataclasses import dataclass
import pandas as pd
from src.components.data_transformation import  Datatransformation
from src.components.model_trainer import ModelTrainer

@dataclass
class DataingestionConfig:
    train_data_path: str=os.path.join('artifacts','train.csv')
    test_data_path: str=os.path.join('artifacts','test.csv')
    raw_data_path: str=os.path.join('artifacts','data.csv')


class Dataingestion:
    def  __init__(self):
        self.ingestion_config=DataingestionConfig()
    def data_intgestion(self):
        logging.info("Enter the data ingestion method")
        try:
            
            df=pd.read_csv(os.path.join('notebook','Housing.csv'))
            logging.info("Read the dataset")
            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path,),exist_ok=True)

            df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)

            train_data,test_data=train_test_split(df,test_size=0.2,random_state=42)

            train_data.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
            test_data.to_csv(self.ingestion_config.test_data_path,index=False,header=True)


            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )


        except Exception as e:
            raise CustomException(e,sys)
        



if __name__=="__main__":
    obj=Dataingestion()
    train_data, test_data = obj.data_intgestion()

    data_transformation = Datatransformation()
    train_arr, test_arr, preprocessor_path = data_transformation.initiate_transformation_object(
        train_data,
        test_data
    )

    modeltrainer = ModelTrainer()
    print(modeltrainer.initilize_model_trainer(train_arr, test_arr))




    