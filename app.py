from fastapi import FastAPI
import pickle

app = FastAPI()

models = pickle.load(open("models.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "API Running"}

@app.get("/predict/{state}")
def predict(state: str):
    if state not in models:
        return {"error": "State not found"}

    model_info = models[state]
    model = model_info["model"]
    model_name = model_info["model_name"]

    if model_name == "arima":
        forecast = model.forecast(56)
    elif model_name == "prophet":
        future = model.make_future_dataframe(periods=56)
        forecast = model.predict(future)['yhat'][-56:]
    else:
        forecast = [0]*56

    return {"forecast": list(map(float, forecast))}