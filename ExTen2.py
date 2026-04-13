# This is for trying different degrees: 1, 2, 3, ...,
try:
    import probml_utils as pml
    from probml_utils import savefig, latexify
except ModuleNotFoundError:
    # ここにあった pip install の行を消しました
    import probml_utils as pml
    from probml_utils import savefig, latexify
try:
    from sklearn.datasets import make_classification
except ModuleNotFoundError:
#    %pip install -qq scikit-learn
    from sklearn.datasets import make_classification
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

latexify(width_scale_factor=2, fig_height=1.85)


def make_data(ntrain, ntest):
    n = ntrain + ntest
    X, y = make_classification(
        n_samples=n, n_features=2, n_redundant=0, n_classes=2, n_clusters_per_class=2, class_sep=0.1, random_state=1
    )
    Xtrain = X[:ntrain, :] #xtrain n first
    ytrain = y[:ntrain] #1 column upto ntrain
    Xtest = X[ntrain:, :] #to the end of matrix
    ytest = y[ntrain:]
    xmin = jnp.min(X[:, 0])
    xmax = jnp.max(X[:, 0])
    ymin = jnp.min(X[:, 1])
    ymax = jnp.max(X[:, 1])
    xx, yy = jnp.meshgrid(jnp.linspace(xmin, xmax, n), jnp.linspace(ymin, ymax, 200))
    return Xtrain, ytrain, Xtest, ytest, xx, yy


def plot_data(ax, X, y, is_train=True):
    X0 = X[:, 0]
    X1 = X[:, 1]
    colors = ["blue", "red"]
    if is_train:
        markers = ["*", "x"]
    else:
        markers = ["s", "o"]
    for i in range(0, 2):
        ax.plot(
            X[y == i, 0], X[y == i, 1], color=colors[i], marker=markers[i], linestyle="None", label="Class {}".format(i)
        )
    ax.set_ylim(-2.75, 2.75)
    plt.legend(loc="upper right")
    plt.xlabel("    \
               ")
    plt.ylabel("   \
               ")
    sns.despine()


def plot_predictions(ax, xx, yy, transformer, model):
    grid = jnp.c_[xx.ravel(), yy.ravel()]
    grid2 = transformer.transform(grid)[:, 1:]
    Z = model.predict(grid2).reshape(xx.shape)
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.55)


ntrain = 150
ntest = 100
Xtrain, ytrain, Xtest, ytest, xx, yy = make_data(ntrain, ntest)


def train_plot():
    #C_list = jnp.logspace(0, 5, 7)
    deg_list=[1,2,4,6,8,10]
#    C=13
    #degree = 4
    plot_list_deg = [1, 2, 4, 6, 8, 10]
    err_train_list = []
    err_test_list = []
    weights_list = []
    for i, degree in enumerate(deg_list):
        transformer = PolynomialFeatures(degree)
        Xtrain_poly_feature = transformer.fit_transform(Xtrain)[:, 1:] #all column go from 1 to n
        model = LogisticRegression('l2') #no shrinkage
        model = model.fit(Xtrain_poly_feature, ytrain) #xaxis (explanatory variables) and dependent variable
        weight = model.coef_[0]
        weights_list.append(weight)
        ytrain_pred = model.predict(Xtrain_poly_feature) #give you the prediction
        nerrors_train = jnp.sum(ytrain_pred != ytrain) # ! means "different from"
        err_train_list.append(nerrors_train / ntrain)
        Xtest_poly_feature = transformer.fit_transform(Xtest)[:, 1:] #
        ytest_pred = model.predict(Xtest_poly_feature)
        nerrors_test = jnp.sum(ytest_pred != ytest)
        err_test_list.append(nerrors_test / ntest)

        if int(degree) in plot_list_deg:
            fig, ax = plt.subplots()
            name = "Degree = {}".format( degree)
            plot_predictions(ax, xx, yy, transformer, model)
            plot_data(ax, Xtrain, ytrain, is_train=True)
            ax.set_title(name)
           # savefig("log_reg_poly_InvReg_{:d}_deg_{:d}".format(int(C), degree))
            plt.savefig("log_reg_poly_deg_{:d}".format( degree))
            plt.draw()

    plt.figure()
    plt.plot(deg_list, err_train_list, "x-", label="Train")
    plt.plot(deg_list, err_test_list, "o-", label="Test")
    plt.legend()
    plt.xscale("log")
    plt.ylim(0, 0.5)
    plt.xlabel("Polynomial Degree")
    plt.title("Train and Test Error v/s degree")
    plt.ylabel("Error Rate")

    sns.despine()
   # savefig("Train & Test Error vs C,degree_{}".format(degree))
    plt.savefig("Train & Test Error vs degree")  # Saves as a PNG file in the current directory
    plt.show()


train_plot()



import time

print("Sleeping for 5 seconds...")
time.sleep(5)  # Pause execution for 5 seconds

#estimate logit model using traditional statistics

import statsmodels.api as sm
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score


X=Xtrain
y=ytrain
# Add a constant term to the independent variables (for the intercept)
X = sm.add_constant(X)
X_test = sm.add_constant(Xtest)


# Fit the logit model
logit_model = sm.Logit(y, X)
logit_result = logit_model.fit()

# Print the summary of the model
print(logit_result.summary())

# Get the coefficients
print("\nCoefficients:")
print(logit_result.params)

# Make predictions (probabilities)
predictions_prob = logit_result.predict(X_test)


# Make binary predictions based on a threshold (e.g., 0.5)
predictions_binary = (predictions_prob > 0.5).astype(int)

# Evaluate the model
accuracy = accuracy_score(ytest, predictions_binary)
print(f"\nError rate on the test set: {1-accuracy:.5f}")
