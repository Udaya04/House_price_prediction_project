import  os
import dill
from src.exception import CustomException
import sys
from sklearn.model_selection import GridSearchCV
from sklearn.metrics  import r2_score


def save_object(file_path,obj):
    try:
        os.makedirs(os.path.dirname(file_path),exist_ok=True)
        with open (file_path,'wb') as f:
            dill.dump(obj=obj,file=f)
    except Exception as e:
        raise CustomException(e,sys)
    



def load_object(file_path):
    try:
        with open (file_path,'rb') as f:
            return dill.load(f)
        
    except Exception as e:
        raise CustomException(e,sys)


def evaluate_model(X_train,y_train,X_test,y_test,models,param=None):
    try:
        report={}
        for model_name,model  in models.items():
            if param and model_name in param and param[model_name]:
                grid=GridSearchCV(estimator=model,
                                  param_grid=param[model_name],
                                  cv=5,
                                  n_jobs=-1)
                grid.fit(X_train,y_train)
                best_model=grid.best_estimator_
                y_pred=best_model.predict(X_test)
            else:
                model.fit(X_train,y_train)
                best_model=model
                y_pred=best_model.predict(X_test)
            score=r2_score(y_test,y_pred)
            report[model_name]=score
            models[model_name]=best_model
        return report


    except  Exception as e:
        raise CustomException(e,sys)
              

        