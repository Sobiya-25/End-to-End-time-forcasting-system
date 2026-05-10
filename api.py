from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "API Running"}

@app.get("/predict")
def predict():
    return {
        "Tamil Nadu": [1200, 1300, 1250, 1400],
        "Kerala": [900, 950, 1000, 1100]
    }