import matplotlib.pyplot as plt
import numpy as np

try:
    from sklearn.preprocessing import PolynomialFeatures
except ModuleNotFoundError:
  #  %pip install -qq scikit-learn
    from sklearn.preprocessing import PolynomialFeatures
from scipy.stats import multivariate_normal as mvn
from sklearn.linear_model import LogisticRegression
import matplotlib.colors as mcol

try:
    import probml_utils as pml
except ModuleNotFoundError:
   # %pip install -qq git+https://github.com/probml/probml-utils.git
    import probml_utils as pml


def create_data(N):
    np.random.seed(234)
    # np.random.RandomState(0)
    C = 0.01 * np.eye(2)
    Gs = [
        mvn(mean=[0.5, 0.5], cov=C),
        mvn(mean=[-0.5, -0.5], cov=C),
        mvn(mean=[0.5, -0.5], cov=C),
        mvn(mean=[-0.5, 0.5], cov=C),
        mvn(mean=[0, 0], cov=C),
    ]
    X = np.concatenate([G.rvs(size=N) for G in Gs])
    y = np.concatenate((1 * np.ones(N), 1 * np.ones(N), 2 * np.ones(N), 2 * np.ones(N), 3 * np.ones(N)))
    return X, y


def plotScatter(X0, X1, y):
    for x0, x1, cls in zip(X0, X1, y):
        colors = ["blue", "black", "red"]
        markers = ["x", "o", "*"]
        color = colors[int(cls) - 1]
        marker = markers[int(cls) - 1]
        plt.scatter(x0, x1, marker=marker, color=color)

nall=100*5
ntrain=150
Xall, yall = create_data(int(nall/5))
#X=Xall
#y=yall
#"""
yall = yall.reshape(-1, 1)
Alldata=np.hstack((yall, Xall))
#reshuffle the data
row_indices = np.random.permutation(Alldata.shape[0])
# Use these indices to reorder the rows
Alldata = Alldata[row_indices]

y=Alldata[0:ntrain,0]
X=Alldata[0:ntrain,1:3]

ytest=Alldata[ntrain:,0]
Xtest=Alldata[ntrain:,1:3]
#"""

nclasses = len(np.unique(y))

models = [LogisticRegression(C=1), LogisticRegression(C=1)]
#models = [LogisticRegression(None), LogisticRegression(None)]

transformers = [PolynomialFeatures(1), PolynomialFeatures(2)]  # no-op

names = ["Linear Logistic Regression", "Quadratic Logistic Regression"]
file_names = ["Linear", "Quad"]

file_type = ".png"  # smaller

for i in range(len(models)):
    transformer = transformers[i]
    XX = transformer.fit_transform(X)[:, 1:]  # skip the first column of 1s
    model = models[i].fit(XX, y)
    # print('experiment %d' % (i))
    XXtest=transformer.fit_transform(Xtest)[:, 1:]  # skip the first column of 1s
    ytest_pred = model.predict(XXtest)
    error_test = sum(ytest_pred != ytest)/(nall-ntrain)*100
    print(f"\nError rate in model {i}: {error_test:.5f} %")
    # xx, yy = np.meshgrid(np.linspace(-1, 1, 150), np.linspace(-1, 1, 150))
    xx, yy = np.meshgrid(np.linspace(-1, 1, 250), np.linspace(-1, 1, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid2 = transformer.transform(grid)[:, 1:]
    Z = model.predict(grid2).reshape(xx.shape)
    fig, ax = plt.subplots()
    # uses gray background for black dots
    plt.pcolormesh(xx, yy, Z, cmap=plt.cm.coolwarm)

    # https://stackoverflow.com/questions/40601997/setting-discrete-colormap-corresponding-to-specific-data-range-in-matplotlib
    # cmap = plt.cm.get_cmap("jet", lut=nclasses)
    # cmap_bounds = np.arange(nclasses+1) - 0.5
    # norm = mcol.BoundaryNorm(cmap_bounds, cmap.N)
    # plt.pcolormesh(xx, yy, Z, cmap=cmap, norm=norm)

    plotScatter(X[:, 0], X[:, 1], y)
    # plt.scatter(X[:,0], X[:,1], y)
    plt.title(names[i])
    plt.draw()
    pml.savefig("logregMulti{}Boundary.png".format(file_names[i]))

plt.show()


import statsmodels.api as sm
import pandas as pd
transformer = transformers[0]
XX = transformer.fit_transform(X)   #[:, 1:]  # do not skip the first column of 1s
modelMNL = sm.MNLogit(y, XX)
result = modelMNL.fit()  #tol=5.14

print(result.summary())
XXtest = transformer.fit_transform(Xtest)   #[:, 1:]  # do not skip the first column of 1s
predMNL=result.predict(XXtest)
pred_class = 1*(predMNL[:,0]>predMNL[:,1])*(predMNL[:,0]>predMNL[:,2]) +    \
                    2*(predMNL[:,1]>predMNL[:,0])*(predMNL[:,1]>predMNL[:,2]) +    \
                    3*(predMNL[:,2]>predMNL[:,0])*(predMNL[:,2]>predMNL[:,1])
error_MNL = sum(pred_class != ytest)/(nall-ntrain)*100
print(f"\nError rate in model {i}: {error_MNL:.5f} %")