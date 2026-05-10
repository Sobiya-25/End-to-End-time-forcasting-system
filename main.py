import pickle
from utils import load_and_preprocess, create_features
from models import train_all_models

FEATURES = ['lag_1','lag_2','lag_3','rolling_mean','rolling_std','day_of_week','month']

df = load_and_preprocess("data/sales.xlsx")

final_models = {}

for state in df['state'].unique():
    state_df = df[df['state'] == state]
    state_df = create_features(state_df)

    split = int(len(state_df) * 0.8)
    train = state_df[:split]
    test = state_df[split:]

    results, models = train_all_models(train, test, FEATURES)

    if len(results) == 0:
        print("No models trained successfully")
    continue
best_model = min(results, key=results.get)
final_models[state] = {
        "model": models[best_model],
        "model_name": best_model
    }

pickle.dump(final_models, open("models.pkl", "wb"))
print("Done")