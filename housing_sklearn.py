from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score, mean_squared_error

X, y = fetch_california_housing(return_X_y=True)

xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

scaler  = MinMaxScaler()

xtrain = scaler.fit_transform(xtrain)
xtest = scaler.transform(xtest)

lasso = Lasso(alpha=1e-20)

lasso.fit(xtrain, ytrain)

ypred = lasso.predict(xtest)

r2 = r2_score(ytest, ypred)
mse = mean_squared_error(ytest, ypred)

print("r2 score: ", r2)
print("mse: ", mse)