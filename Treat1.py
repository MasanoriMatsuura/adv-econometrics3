# Main imports
import matplotlib
matplotlib.use('TkAgg') # Or try TkAgg 'Qt5Agg', 'WXAgg'
import matplotlib.pyplot as plt


from econml.metalearners import TLearner, SLearner, XLearner, DomainAdaptationLearner
from econml.inference import BootstrapInference
from econml.inference import StatsModelsInference

# Helper imports
import numpy as np
from numpy.random import binomial, multivariate_normal, normal, uniform
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LogisticRegression

# Define DGP
def generate_data(n, d, controls_outcome, treatment_effect, propensity):
    """Generate population data for given untreated_outcome, treatment_effect and propensity functions.

    Parameters
    ----------
        n (int): population size
        d (int): number of covariates
        controls_outcome (func): untreated outcome conditional on covariates
        treatment_effect (func): treatment effect conditional on covariates
        propensity (func): probability of treatment conditional on covariates
    """
    # Generate covariates
    X = multivariate_normal(np.zeros(d), np.diag(np.ones(d)), n)
    # Generate treatment
    T = np.apply_along_axis(lambda x: binomial(1, propensity(x), 1)[0], 1, X)
    # Calculate outcome
    Y0 = np.apply_along_axis(lambda x: controls_outcome(x), 1, X)
    treat_effect = np.apply_along_axis(lambda x: treatment_effect(x), 1, X)
    Y = Y0 + treat_effect * T
    return (Y, T, X)

# controls outcome, treatment effect, propensity definitions
def generate_controls_outcome(d):
    beta = uniform(-3, 3, d)
    return lambda x: np.dot(x, beta) + normal(0, 1)
def treatment_effect(x):
    return (1 if x[1] > 0.1 else 0) * 8
def propensity(x):
    return 0.8 if x[2] > -0.5 and x[2] < 0.5 else 0.2

# DGP constants and test data
d = 5
n = 1000
n_test = 250
controls_outcome = generate_controls_outcome(d)
X_test = multivariate_normal(np.zeros(d), np.diag(np.ones(d)), n_test)
delta = 6/n_test
X_test[:, 1] = np.arange(-3, 3, delta)

Y, T, X = generate_data(n, d, controls_outcome, treatment_effect, propensity)

# Instantiate T learner
models1 = GradientBoostingRegressor(n_estimators=100, max_depth=6, min_samples_leaf=int(n/100))
#models2=LinearRegression()

T_learner = TLearner(models=[models1, models1])
# Train T_learner
T_learner.fit(Y, T, X=X) # You can adjust n_bootstrap_samples)

# Estimate treatment effects on test data
T_te = T_learner.effect(X_test)

"""
T_learner.fit(Y, T, X=X, inference=BootstrapInference(n_bootstrap_samples=100)) # You can adjust n_bootstrap_samples)
T_te = T_learner.effect(X_test)
Tinfer=T_learner.effect_inference(X_test)
te_interval = Tinfer.conf_int(alpha=0.05)  # 1-alpha is the confidence level of the interval
te_stderr = Tinfer.stderr
te_lower_bound = te_interval[0]
te_upper_bound = te_interval[1]

### Plot confidence interval
plt.figure(figsize=(7, 5))
plt.plot(X_test[:, 1], np.apply_along_axis(treatment_effect, 1, X_test), color='black', ls='--', label='True Treatment Effect')
plt.plot(X_test[:, 1], T_te, label="T-learner estimate", ls='--')
plt.plot(X_test[:, 1], te_upper_bound, label="upper bound", color='red')
plt.plot(X_test[:, 1], te_lower_bound, label="lower bound", color='red')
plt.xlabel('$x_2$')
plt.ylabel('Treatment Effect')
plt.legend()
plt.savefig("Conf Int T-Learner ")  # Saves as a PNG file in the current directory
plt.show()
"""


# Instantiate S learner
overall_model = GradientBoostingRegressor(n_estimators=100, max_depth=6, min_samples_leaf=int(n/100))
S_learner = SLearner(overall_model=overall_model)
# Train S_learner
S_learner.fit(Y, T, X=X)
# Estimate treatment effects on test data
S_te = S_learner.effect(X_test)

# Instantiate X learner
models1 = GradientBoostingRegressor(n_estimators=100, max_depth=6, min_samples_leaf=int(n/100))
models2= LinearRegression()
propensity_model = RandomForestClassifier(n_estimators=100, max_depth=6,
                                                  min_samples_leaf=int(n/100))
X_learner = XLearner(models=[models1, models1], propensity_model=propensity_model)
# Train X_learner
X_learner.fit(Y, T, X=X)
# Estimate treatment effects on test data
X_te = X_learner.effect(X_test)


# Instantiate Domain Adaptation learner
models = GradientBoostingRegressor(n_estimators=100, max_depth=6, min_samples_leaf=int(n/100))
final_models = GradientBoostingRegressor(n_estimators=100, max_depth=6, min_samples_leaf=int(n/100))
propensity_model = RandomForestClassifier(n_estimators=100, max_depth=6,
                                                  min_samples_leaf=int(n/100))
DA_learner = DomainAdaptationLearner(models=models,
                                     final_models=final_models,
                                     propensity_model=propensity_model)
# Train DA_learner
DA_learner.fit(Y, T, X=X)
# Estimate treatment effects on test data
DA_te = DA_learner.effect(X_test)

# Instantiate Doubly Robust Learner
from econml.dr import DRLearner
outcome_model = GradientBoostingRegressor(n_estimators=100, max_depth=6, min_samples_leaf=int(n/100))
pseudo_treatment_model = GradientBoostingRegressor(n_estimators=100, max_depth=6, min_samples_leaf=int(n/100))
propensity_model = RandomForestClassifier(n_estimators=100, max_depth=6,
                                                 min_samples_leaf=int(n/100))
#outcome_model=LinearRegression()
#pseudo_treatment_model =LinearRegression()
#propensity_model = LogisticRegression(solver='liblinear') # You can adjust solver and other parameters

DR_learner = DRLearner(model_regression=outcome_model, model_propensity=propensity_model,
                       model_final=pseudo_treatment_model, cv=5)
# Train DR_learner
DR_learner.fit(Y, T, X=X)
# Estimate treatment effects on test data
DR_te = DR_learner.effect(X_test)


### Comparison plot of the different learners
plt.figure(figsize=(7, 5))
plt.plot(X_test[:, 1], np.apply_along_axis(treatment_effect, 1, X_test), color='black', ls='--', label='Baseline')
plt.scatter(X_test[:, 1], T_te, label="T-learner")
plt.scatter(X_test[:, 1], S_te, label="S-learner")
plt.scatter(X_test[:, 1], DA_te, label="DA-learner")
plt.scatter(X_test[:, 1], X_te, label="X-learner")
plt.scatter(X_test[:, 1], DR_te, label="DR-learner")
plt.xlabel('$x_2$')
plt.ylabel('Treatment Effect')
plt.legend()
plt.savefig("Comparison 1")  # Saves as a PNG file in the current directory
plt.show()

# Visualization of bias distribution
expected_te = np.apply_along_axis(treatment_effect, 1, X_test)
plt.figure()
plt.violinplot([np.abs(T_te - expected_te),
                np.abs(S_te - expected_te),
                np.abs(DA_te - expected_te),
                np.abs(X_te - expected_te),
                np.abs(DR_te - expected_te)
               ], showmeans=True)
plt.ylabel("Bias distribution")
plt.xticks([1, 2, 3, 4, 5], ['T-learner', 'S-learner', 'DA-learner', 'X-learner', 'DR-learner'])
plt.savefig("Comparison 2")  # Saves as a PNG file in the current directory
plt.show()

"""
#calculate quantiles
atto= [0.25, 0.5, 0.75]
quantilesT = np.quantile(np.abs(T_te - expected_te), atto)
quantilesS = np.quantile(np.abs(S_te - expected_te), atto)
quantilesDA = np.quantile(np.abs(DA_te - expected_te), atto)
quantilesX = np.quantile(np.abs(X_te - expected_te), atto)
quantilesDR = np.quantile(np.abs(DR_te - expected_te), atto)

print("T-Learner", quantilesT)
print("S-Learner", quantilesS)
print("DA-Learner", quantilesDA)
print("X-Learner", quantilesX)
print("DR-Learner", quantilesDR)
"""


"""
#second dataset
from econml.data.dgps import ihdp_surface_B

Y, T, X, expected_te = ihdp_surface_B()

# T-learner
T_learner.fit(Y, T, X=X)
T_te = T_learner.effect(X)

# S-learner
S_learner.fit(Y, T, X=X)
S_te = S_learner.effect(X)

# X-learner
X_learner.fit(Y, T, X=X)
X_te = X_learner.effect(X)

# Domain adaptation learner
DA_learner.fit(Y, T, X=X)
DA_te = DA_learner.effect(X)

# Doubly robust learner
DR_learner.fit(Y, T, X=X)
DR_te = DR_learner.effect(X)

# Visualization of bias distribution
plt.figure()
plt.violinplot([np.abs(T_te - expected_te),
                np.abs(S_te - expected_te),
                np.abs(DA_te - expected_te),
                np.abs(X_te - expected_te),
                np.abs(DR_te - expected_te)
               ], showmeans=True)
plt.ylabel("Bias distribution")
plt.xticks([1, 2, 3, 4, 5], ['T-learner', 'S-learner', 'DA-learner', 'X-learner', 'DR-learner'])
plt.savefig("Comparison 3")  # Saves as a PNG file in the current directory
plt.show()

"""