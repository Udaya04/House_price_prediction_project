import pandas as pd
import sys
import os
import numpy as np
from src.exception import CustomException
from src.logger import logging
from sklearn.compose  import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder
from sklearn.impute  import SimpleImputer
from dataclasses import dataclass
from sklearn.pipeline  import Pipeline
from src.utils import save_object



@dataclass
class DatatransformationConfig:
    preprocessor_obj_file_path=os.path.join('artifacts','preprocessor.pkl').replace("\\","/")

class Datatransformation:
    def __init__(self):
        self.transformation_config=DatatransformationConfig()
    def data_transformation_pro(self):
        logging.info("Data transformation starts")
        try:
            num_columns=['area','bedrooms','bathrooms','parking']
            cat_columns=['mainroad', 'guestroom', 'airconditioning', 'furnishingstatus']

            num_pipeline=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='median')),
                    ('scaler',StandardScaler())
                ]
            )

            cat_pipeline=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='most_frequent')),
                    ('OneHot',OneHotEncoder(drop='first')),
                    ('scaler',StandardScaler(with_mean=False))
                ]
            )

            logging.info("Numerical and Categorical Column Completed")

            preprocessor = ColumnTransformer(
                transformers=[
                    ('num_pipeline', num_pipeline, num_columns),
                    ('cat_pipeline', cat_pipeline, cat_columns)
                ]
            )
            logging.info('preprocessor pipleine Completed')

            return preprocessor





        except Exception as e:
            raise CustomException(e,sys)
        

    def initiate_transformation_object(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Read train and test data successfully")

            target = 'price'

            X_train = train_df.drop(columns=[target])
            y_train = train_df[target]

            X_test = test_df.drop(columns=[target])
            y_test = test_df[target]

            preprocessor_obj = self.data_transformation_pro()

            X_train_scaled = preprocessor_obj.fit_transform(X_train)
            X_test_scaled = preprocessor_obj.transform(X_test)

            # Safe concatenation
            train_arr = np.concatenate([X_train_scaled, np.array(y_train).reshape(-1, 1)], axis=1)
            test_arr = np.concatenate([X_test_scaled, np.array(y_test).reshape(-1, 1)], axis=1)

            # Ensure folder exists before saving
            os.makedirs(os.path.dirname(self.transformation_config.preprocessor_obj_file_path), exist_ok=True)

            save_object(
                file_path=self.transformation_config.preprocessor_obj_file_path,
                obj=preprocessor_obj
            )

            logging.info("Data transformation completed successfully")

            return train_arr, test_arr, self.transformation_config.preprocessor_obj_file_path

        except Exception as e:
            logging.error(f"Data Transformation Error: {e}")
            raise CustomException(e, sys)



        

        
   

    




