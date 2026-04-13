# Tensorflow
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import statistics

import tensorflow as tf

from tensorflow import keras

print("tf version {}".format(tf.__version__))
tf.config.list_physical_devices('GPU')


# [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]


import os

import tensorflow_probability as tfp
import scipy.stats
from pprint import pprint
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import statistics
import math

import matplotlib
matplotlib.use('TkAgg')  # Or another backend like 'Qt5Agg' if you have it
import matplotlib.pyplot as plt


from IPython import display

sns.set(style="ticks", color_codes=True)

tfd = tfp.distributions

np.random.seed(12345)
tf.random.set_seed(12345)


try:
    # Disable all GPUS
    tf.config.set_visible_devices([], 'GPU')
    visible_devices = tf.config.get_visible_devices()
    for device in visible_devices:
        assert device.device_type != 'GPU'
except:
    # Invalid device or cannot modify virtual devices once initialized.
    pass


# Make data

x_range = [-20, 60]  # test
# x_ranges = [[-20, -10], [0, 20], [40, 50]]
# ns = [10, 10, 10]

# x_ranges = [ [-10,-5], [15,25], [35,50]]
# ns = [400, 400, 400]

x_ranges = [[-20, 60]]
ns = [1000]
n_tst = [100]

def load_dataset():
    def s(x):  # std of noise
        g = (x - x_range[0]) / (x_range[1] - x_range[0])
        return 0.25 + g ** 2.0

    x = []
    y = []
    for i in range(len(ns)):
        n = ns[i]
        xr = x_ranges[i]
        # x1 = (xr[1] - xr[0]) * np.random.rand(n) + xr[0]
        x1 = np.linspace(xr[0], xr[1], n)
        eps = np.random.randn(n) * s(x1)
        y1 = (1 * np.sin(0.2 * x1) + 0.1 * x1) + eps
        x = np.concatenate((x, x1))
        y = np.concatenate((y, y1))
    # print(x.shape)
    x = x[..., np.newaxis]
    x_tst = []
    y_tst = []
    for i in range(len(n_tst)):
        n = n_tst[i]
        xr = x_ranges[i]
        # x1 = (xr[1] - xr[0]) * np.random.rand(n) + xr[0]
        x1 = np.linspace(xr[0], xr[1], n)
        eps = np.random.randn(n) * s(x1)
        y1 = (1 * np.sin(0.2 * x1) + 0.1 * x1) + eps
        x_tst = np.concatenate((x_tst, x1))
        y_tst = np.concatenate((y_tst, y1))
    x_tst = x_tst[..., np.newaxis]
#    y_tst = y_tst.reshape(-1, 1)
#    x_tst = np.linspace(*x_range, num=n_tst).astype(np.float32)
#    x_tst = x_tst[..., np.newaxis]
#    hoho=np.random.rand(n_tst)
#    hoho = hoho.reshape(-1, 1)
#    y_tst = (1 * np.sin(0.2 * x_tst) + 0.1 * x_tst)+hoho*s(x_tst)
    return y, x, x_tst, y_tst


y, x, x_tst, y_tst = load_dataset()

#print(statistics.stdev(y))
#print(statistics.stdev(y_tst))

plt.figure()
plt.plot(x, y, "b.", label="observed")
# save_fig('nonlinreg_1d_hetero_data.pdf')
plt.show()



# Make model


def make_mlp(units):
    # Makes a stack of dense layers with Relu activations on hidden layers.
    # units=[2,10,1] has 2 inputs, 1 hidden layer with 10 units, and 1 linear output
    layers = []
    nlayers = len(units)
    for i in range(nlayers - 2):
        layers += [tf.keras.layers.Dense(units[i + 1], activation="relu", input_shape=(units[i],))]
    layers += [tf.keras.layers.Dense(units[nlayers - 1], activation=None)]
    return tf.keras.Sequential(layers)


# mlp = make_mlp([2, 10, 20, 1])
# mlp.summmary()


class DensityNetwork(tf.keras.Model):
    """Multilayer fully-connected neural network, with
    two heads to predict both the mean and the standard deviation.
    Parameters
    ----------
    units : List[int]
        Number of output dimensions for each layer
        in the core network.
    head_units : List[int]
        Number of output dimensions for each layer
        in the head networks.
    fixed_variance: float or None if learned
        If not None, then the output variance is a constant.
    name : None or str
        Name for the layer
    """

    def __init__(self, units, head_units, fixed_variance=None, name=None):

        # Initialize
        super(DensityNetwork, self).__init__(name=name)

        # Create sub-networks
        # self.core_net = DenseNetwork(units)
        # self.loc_net = DenseNetwork([units[-1]]+head_units)
        # self.std_net = DenseNetwork([units[-1]]+head_units)

        self.core_net = make_mlp(units)
        self.loc_net = make_mlp([units[-1]] + head_units)
        self.std_net = make_mlp([units[-1]] + head_units)
        self.fixed_variance = fixed_variance

    def call(self, x):
        """Pass data through the model
        Returns tfd.Normal() for 1d eventsize and x.shape[0] sample size
        """
        x = self.core_net(x)
        x = tf.nn.relu(x)     # x= max(x,0)
        # Make predictions with each head network
        loc_preds = self.loc_net(x)
        nn=loc_preds.shape[0]

        if self.fixed_variance is not None:
            std_preds = np.sqrt(self.fixed_variance).astype("float32")  # homoscedastic case
            std_preds = tf.ones(shape=(nn,1))*std_preds
        else:
            std_preds = 1e-3 + 0.05 * self.std_net(x)         #heteroscedastic case
            std_preds = tf.nn.softplus(std_preds)         # std_preds=log(1+exp(std_preds)), makes it positive

        # - The input 'x' goes through the 'core_net'.
        # - The output of the core network is passed through a ReLU activation: x=max(x,0)
        # - The 'loc_net' predicts the mean ('loc_preds').
        # - If `fixed_variance` is set, the standard deviation is constant.
        # Otherwise, the 'std_net' predicts a value that is then transformed
        # using `softplus` to ensure it's positive (as standard deviation must be).
        # A small constant (1e-3) is added before `softplus` for stability.
        # return tfd.Normal(loc=loc_preds, scale=std_preds)
        return tf.stack((loc_preds, std_preds), axis=1)


# When we fit with fixed variance, minimizing NLL is equivalent
# to minimizing MSE. In this case, we compute the MLE of sigma^2 after training
# using the MSE the residuals.

fixed_vars = [1, None]
y = y.reshape(-1, 1)

LogLikHetero=0
LogLikHomo=0

for fixed_var in fixed_vars:
    model = DensityNetwork([1, 50, 50], [20, 1], fixed_var)
#    model = DensityNetwork([1,3,2], [4,1], fixed_var)


    def negloglik(y_true, pred):
        hasha=0.5 * (tf.square((y_true[:,0] - pred[:, 0]) / pred[:, 1])) + \
        (tf.math.log(pred[:,1]))
        return tf.reduce_mean(hasha)
    model.compile(optimizer=tf.optimizers.Adam(learning_rate=0.01), loss=negloglik)
    history = model.fit(x, y, epochs=500, batch_size=100, verbose=False)
    if fixed_var is not None:   #homoscedastic case
        # estimate MLE of sigma
        yhat_train = model(x)
        ypred = yhat_train[:, 0]
        residuals = y - ypred
        mse = np.mean((residuals**2))
        # mse = scipy.stats.trim_mean(residuals ** 2, proportiontocut=0.1)
        model.fixed_variance = mse
        # print(model.fixed_variance)

    yhat = model(x_tst)  # mean and variance given x

    plt.figure()
    plt.plot(history.history["loss"], label="Train")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("NLL")
    plt.show()

    plt.figure()
    plt.plot(x, y, "b.", label="observed")
    m = yhat[:,0]
    s = yhat[:,1]
    plt.plot(x_tst, m, "r", linewidth=4, label="mean")
    plt.plot(x_tst, m + 2 * s, "g", linewidth=2, label=r"mean + 2 stddev")
    plt.plot(x_tst, m - 2 * s, "g", linewidth=2, label=r"mean - 2 stddev")
    plt.show()
    if fixed_var is not None:
        y_tst = y_tst.reshape(-1, 1)
        resi2=(y_tst-m)**2
        LogLikHomo = -0.5*np.sum(resi2/mse)-0.5*n_tst[0]*math.log(2*math.pi*mse)

    if fixed_var is None:
        y_tst = y_tst.reshape(-1, 1)
        resi2 = (y_tst - m) ** 2
        porsi= -0.5*np.sum(resi2/(s**2))-np.sum(tf.math.log(s))
        #print(porsi)
        LogLikHetero = porsi-0.5*n_tst[0]*math.log(2*math.pi)


print("--- Core Network Weights ---")
for i, layer in enumerate(model.core_net.layers):
    if isinstance(layer, tf.keras.layers.Dense):
        weights, biases = layer.get_weights()
        print(f"Layer {i} ({layer.name}):")
        print("  Weights (shape: {}):\n{}".format(weights.shape, weights))
        print("  Biases (shape: {}):\n{}".format(biases.shape, biases))
        print("-" * 30)

print("\n--- Location Network Weights ---")
for i, layer in enumerate(model.loc_net.layers):
    if isinstance(layer, tf.keras.layers.Dense):
        weights, biases = layer.get_weights()
        print(f"Layer {i} ({layer.name}):")
        print("  Weights (shape: {}):\n{}".format(weights.shape, weights))
        print("  Biases (shape: {}):\n{}".format(biases.shape, biases))
        print("-" * 30)

print("\n--- Standard Deviation Network Weights ---")
for i, layer in enumerate(model.std_net.layers):
    if isinstance(layer, tf.keras.layers.Dense):
        weights, biases = layer.get_weights()
        print(f"Layer {i} ({layer.name}):")
        print("  Weights (shape: {}):\n{}".format(weights.shape, weights))
        print("  Biases (shape: {}):\n{}".format(biases.shape, biases))
        print("-" * 30)

print(f"log like in Test data for homoscedastic model {LogLikHomo}")
print(f"log like in Test data for heteroscedastic model {LogLikHetero}")