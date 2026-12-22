import pandas as pd
import numpy as np
import joblib
import property_features
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
model = joblib.load('price_model.joblib')
X = pd.read_csv('X_test.csv', index_col='row_id')
y = pd.read_csv('y_test.csv', index_col='row_id')['price_egp'].reindex(X.index)
assert y.notna().all()
pred = model.predict(X)
print('R2:', r2_score(y,pred))
print('MAE (EGP):', mean_absolute_error(y,pred))
print('RMSE (EGP):', np.sqrt(mean_squared_error(y,pred)))
plt.scatter(y,pred,alpha=.25); lo=min(y.min(),pred.min()); hi=max(y.max(),pred.max()); plt.plot([lo,hi],[lo,hi],'k--'); plt.xlabel('Actual (EGP)'); plt.ylabel('Predicted (EGP)'); plt.show()
plt.scatter(pred,y-pred,alpha=.25); plt.axhline(0,color='k',linestyle='--'); plt.xlabel('Predicted (EGP)'); plt.ylabel('Residual (EGP)'); plt.show()
