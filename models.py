import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def train_all_models(train, test, features):
    results = {}
    models = {}

    try:
        arima = ARIMA(train['sales'], order=(5,1,0)).fit()
        preds = arima.forecast(len(test))
        results['arima'] = rmse(test['sales'], preds)
        models['arima'] = arima
    except:
        pass

    try:
        df_p = train[['date','sales']].rename(columns={'date':'ds','sales':'y'})
        prophet = Prophet()
        prophet.fit(df_p)

        future = prophet.make_future_dataframe(periods=len(test))
        forecast = prophet.predict(future)
        preds = forecast['yhat'][-len(test):].values

        results['prophet'] = rmse(test['sales'], preds)
        models['prophet'] = prophet
    except:
        pass

    try:
        xgb = XGBRegressor(n_estimators=100)
        xgb.fit(train[features], train['sales'])
        preds = xgb.predict(test[features])

        results['xgboost'] = rmse(test['sales'], preds)
        models['xgboost'] = xgb
    except:
        pass

    return results, models