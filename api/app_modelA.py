from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import datetime
import numpy as np
import uvicorn

app = FastAPI()


class PredictionRequest(BaseModel):
    features : list
    feedback:int | None

@app.get('/')
def home():
    return {'Welcome Home'}


modelA = pickle.load(open('./models/model_a.pkl','rb'))

@app.post("/predict")
def modelA_predict(request: PredictionRequest):

    data = request.features
    feedback = request.feedback
    prediction = modelA.predict([np.array(data)])

    feature_str = ";".join(map(str, data))

    with open("./logs/predictionA.log", "a") as f:
        f.write(
            f"{datetime.datetime.now()},ModelA,{feature_str},{float(prediction[0])},{feedback}\n"
        )

    return {
        "model": "ModelA",
        "prediction": float(prediction[0]),
        "logged": True
    }


if __name__ == '__main__':
    uvicorn.run(app,host='0.0.0.0',port=8000)