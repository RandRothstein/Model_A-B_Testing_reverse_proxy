from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import datetime
import numpy as np
import uvicorn

class responseBody(BaseModel):
    feature : list
    feedback : int | None

modelB = pickle.load(open('./models/model_b.pkl','rb'))

app = FastAPI()

@app.post('/predict')
def modelB_predict(request: responseBody):

    data = request.feature
    feedback= request.feedback
    
    prediction = modelB.predict([np.array(data)])

    feature_str = ";".join(map(str,data))


    with open('./logs/predictionB.log','a') as f:
        f.write(
            f"{datetime.datetime.now()}, ModelB,{feature_str},{float(prediction[0])},{feedback}"
        )

    return {
        "model":"ModelB",
        "Prediction": float(prediction[0]),
        "logged": True
    }

if __name__ == '__main__':
    uvicorn.run(app,host='0.0.0.0', port=7000)