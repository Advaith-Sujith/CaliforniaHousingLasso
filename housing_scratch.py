import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

X, y = fetch_california_housing(return_X_y=True)

xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

ytrain = ytrain.reshape(-1, 1)
ytest = ytest.reshape(-1, 1)

xmin = np.min(xtrain, axis=0)
xmax = np.max(xtrain, axis=0)
xtrain = ( xtrain - xmin ) / ( xmax - xmin )
xtest = ( xtest - xmin ) / ( xmax - xmin )

W = np.random.rand(8, 1)
B = np.zeros((1,1))

def h(x):
    return np.dot(x, W) + B

def cost(H, Y, a):
    m = H.shape[0]
    mse = (1/m) * np.sum((H-Y)**2)
    l1 = a*np.sum(np.abs(W))
    return mse+l1

def w_grad(X, H, Y, a):
    m = H.shape[0]
    return (2/m) * np.dot(X.T, (H-Y)) + a*np.sign(W)

def b_grad(H, Y):
    m = H.shape[0]
    return (2/m)*np.sum(H-Y)
    

lr = 0.01
a = 1e-20
for epoch in range(100000):
    H = h(xtrain)

    c = cost(H, ytrain, a)

    W -= lr*w_grad(xtrain, H, ytrain, a)
    B -= lr*b_grad(H, ytrain)

    if epoch%100 == 0:
        print("cost: ", c)

H = h(xtest)

m = H.shape[0]

mse = (1/m)*np.sum((H-ytest)**2)

ssres = np.sum((ytest-H)**2)
sstot = np.sum((ytest-np.mean(ytest))**2)

r2 = 1-(ssres/sstot)

print("r2 score: ", r2)
print("mse: ", mse)