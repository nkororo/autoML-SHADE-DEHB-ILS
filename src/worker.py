from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (
    LogisticRegression, Ridge, Lasso, ElasticNet,
    SGDRegressor, BayesianRidge, HuberRegressor, LinearRegression
)
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier,
    ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from config import get_classification_space, get_regression_space
import time
seed = 42

# Ignor Convergence Warnings (When the buget is too low for some models to perform)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", module="dehb")


class DEHB_Worker:
    """
    The DEHB_Worker class handles the data lifecycle and model evaluation.
    It acts as a mediator between the optimizer's abstract configurations
    and the concrete Scikit-Learn implementations.
    """
    def __init__(self, X, y, task_type="Classification"):
        self.X = X
        self.y = y
        self.task_type = task_type

        # Split the dataset into training and validation sets (80/20)
        self.X_train, self.X_valid, self.y_train, self.y_valid = train_test_split(
            self.X, self.y, test_size=0.2, random_state=seed
        )

        # Perform initial data cleaning and validation
        self.data_cleaning()

    def get_space(self):
        if self.task_type in ["Clasificare", "Classification"]:
            return get_classification_space()
        elif self.task_type in ["Regresie", "Regression"]:
            return get_regression_space()
        else:
            raise ValueError(f"Task unknown: {self.task_type}")

    def build_model(self, config):
        """
        Factory method that instantiates Scikit-Learn estimators based on
        the 'estimator' key in the configuration dictionary.
        """
        model_type = config["estimator"]

        try:
            if self.task_type in ["Clasificare", "Classification"]:
                if model_type == "lr":
                    n_classes = len(np.unique(self.y_train))
                    penalty = config.get("lr:penalty", "l2")
                    solver = config.get("lr:solver", "liblinear")

                    if n_classes > 2 and solver == "liblinear":
                        solver = "lbfgs"
                        if penalty == "l1": solver = "saga"

                    if penalty == "l1" and solver not in ["liblinear", "saga"]:
                        solver = "saga"
                    elif penalty == "elasticnet":
                        solver = "saga"

                    l1_val = config.get("lr:l1_ratio")
                    if l1_val is None:
                        l1_val = 0.5

                    if penalty == "l1":
                        actual_l1_ratio = 1.0
                    elif penalty == "l2":
                        actual_l1_ratio = 0.0
                    else:
                        actual_l1_ratio = l1_val

                    return LogisticRegression(
                        C=config.get("lr:C", 1.0),
                        tol=config.get("lr:tol", 1e-4),
                        fit_intercept=config.get("lr:fit_intercept", True),
                        intercept_scaling=config.get("lr:intercept_scaling", 1.0),
                        max_iter=int(config.get("lr:max_iter", 1000)),
                        solver=solver,
                        l1_ratio=actual_l1_ratio,
                        class_weight=None if config.get("lr:class_weight") == "none" else "balanced",
                        random_state=seed
                    )

                elif model_type == "rf":
                    cw = config.get("rf:class_weight")
                    if cw == "none": cw = None

                    return RandomForestClassifier(
                        n_estimators=config.get("rf:n_estimators", 100),
                        criterion=config.get("rf:criterion", "gini"),
                        max_depth=config.get("rf:max_depth", 20),
                        min_samples_split=config.get("rf:min_samples_split", 2),
                        min_samples_leaf=config.get("rf:min_samples_leaf", 1),
                        min_weight_fraction_leaf=config.get("rf:min_weight_fraction_leaf", 0.0),
                        max_features=config.get("rf:max_features", "sqrt"),
                        max_leaf_nodes=config.get("rf:max_leaf_nodes", 500),
                        min_impurity_decrease=config.get("rf:min_impurity_decrease", 0.0),
                        bootstrap=config.get("rf:bootstrap", True),
                        oob_score=config.get("rf:oob_score", False) if config.get("rf:bootstrap") else False,
                        max_samples=config.get("rf:max_samples", None) if config.get("rf:bootstrap") else None,
                        class_weight=cw,
                        ccp_alpha=config.get("rf:ccp_alpha", 0.0),
                        n_jobs=-1,
                        random_state=seed
                    )

                elif model_type == "et":
                    cw = config.get("et:class_weight")
                    if cw == "none": cw = None
                    return ExtraTreesClassifier(
                        n_estimators=config.get("et:n_estimators", 100),
                        criterion=config.get("et:criterion", "gini"),
                        max_depth=config.get("et:max_depth", 20),
                        min_samples_split=config.get("et:min_samples_split", 2),
                        min_samples_leaf=config.get("et:min_samples_leaf", 1),
                        min_weight_fraction_leaf=config.get("et:min_weight_fraction_leaf", 0.0),
                        max_features=config.get("et:max_features", "sqrt"),
                        max_leaf_nodes=config.get("et:max_leaf_nodes", 500),
                        min_impurity_decrease=config.get("et:min_impurity_decrease", 0.0),
                        bootstrap=config.get("et:bootstrap", True),
                        oob_score=config.get("et:oob_score", False) if config.get("et:bootstrap") else False,
                        max_samples=config.get("et:max_samples", None) if config.get("et:bootstrap") else None,
                        class_weight=cw,
                        ccp_alpha=config.get("et:ccp_alpha", 0.0),
                        n_jobs=-1,
                        random_state=seed
                    )

                elif model_type == "gb":
                    return GradientBoostingClassifier(
                        loss=config.get("gb:loss", "log_loss"),
                        learning_rate=config.get("gb:learning_rate", 0.1),
                        n_estimators=config.get("gb:n_estimators", 100),
                        subsample=config.get("gb:subsample", 1.0),
                        criterion=config.get("gb:criterion", "friedman_mse"),
                        max_depth=config.get("gb:max_depth", 3),
                        min_samples_split=config.get("gb:min_samples_split", 2),
                        min_samples_leaf=config.get("gb:min_samples_leaf", 1),
                        min_weight_fraction_leaf=config.get("gb:min_weight_fraction_leaf", 0.0),
                        max_features=config.get("gb:max_features", "sqrt"),
                        max_leaf_nodes=config.get("gb:max_leaf_nodes", 100),
                        min_impurity_decrease=config.get("gb:min_impurity_decrease", 0.0),
                        ccp_alpha=config.get("gb:ccp_alpha", 0.0),
                        tol=config.get("gb:tol", 1e-4),
                        n_iter_no_change=config.get("gb:n_iter_no_change", None),
                        validation_fraction=config.get("gb:validation_fraction", 0.1),
                        random_state=seed
                    )

                elif model_type == "hgb":
                    return HistGradientBoostingClassifier(
                        loss="log_loss",
                        learning_rate=config.get("hgb:learning_rate", 0.1),
                        max_iter=config.get("hgb:max_iter", 100),
                        max_leaf_nodes=config.get("hgb:max_leaf_nodes", 31),
                        max_depth=config.get("hgb:max_depth", 10),
                        min_samples_leaf=config.get("hgb:min_samples_leaf", 20),
                        l2_regularization=config.get("hgb:l2_regularization", 0.0),
                        max_features=config.get("hgb:max_features", 1.0),
                        max_bins=config.get("hgb:max_bins", 255),
                        early_stopping=config.get("hgb:early_stopping", "auto"),
                        validation_fraction=config.get("hgb:validation_fraction", 0.1),
                        n_iter_no_change=config.get("hgb:n_iter_no_change", 10),
                        tol=config.get("hgb:tol", 1e-7),
                        class_weight=None if config.get("hgb:class_weight") == "none" else "balanced",
                        random_state=seed
                    )

                elif model_type == "adaboost":
                    depth = config.get("adaboost:base_depth", 1)
                    return AdaBoostClassifier(
                        estimator=DecisionTreeClassifier(max_depth=int(depth)),
                        n_estimators=config.get("adaboost:n_estimators", 50),
                        learning_rate=config.get("adaboost:learning_rate", 1.0),
                        random_state=seed
                    )

                elif model_type == "svm":
                    kernel = config.get("svm:kernel", "rbf")
                    return SVC(
                        C=config.get("svm:C", 1.0),
                        kernel=kernel,
                        degree=config.get("svm:degree", 3) if kernel == "poly" else 3,
                        gamma=config.get("svm:gamma", "scale"),
                        coef0=config.get("svm:coef0", 0.0) if kernel in ["poly", "sigmoid"] else 0.0,
                        shrinking=config.get("svm:shrinking", True),
                        tol=config.get("svm:tol", 1e-3),
                        class_weight=None if config.get("svm:class_weight") == "none" else "balanced",
                        decision_function_shape=config.get("svm:decision_function_shape", "ovr"),
                        break_ties=config.get("svm:break_ties", False),
                        max_iter=config.get("svm:max_iter", -1),
                        probability=True,
                        random_state=seed
                    )

                elif model_type == "dt":
                    cw = config.get("dt:class_weight")
                    if cw == "none":
                        cw = None

                    return DecisionTreeClassifier(
                        criterion=config.get("dt:criterion", "gini"),
                        splitter=config.get("dt:splitter", "best"),
                        max_depth=int(config.get("dt:max_depth", 20)) if config.get(
                            "dt:max_depth") is not None else None,
                        min_samples_split=int(config.get("dt:min_samples_split", 2)),
                        min_samples_leaf=int(config.get("dt:min_samples_leaf", 1)),
                        min_weight_fraction_leaf=config.get("dt:min_weight_fraction_leaf", 0.0),
                        max_features=config.get("dt:max_features", None),
                        max_leaf_nodes=int(config.get("dt:max_leaf_nodes", 500)) if config.get(
                            "dt:max_leaf_nodes") is not None else None,
                        min_impurity_decrease=config.get("dt:min_impurity_decrease", 0.0),
                        class_weight=cw,
                        ccp_alpha=config.get("dt:ccp_alpha", 0.0),
                        random_state=seed
                    )

                elif model_type == "knn":
                    metric = config.get("knn:metric", "minkowski")
                    algo = config.get("knn:algorithm", "auto")
                    return KNeighborsClassifier(
                        n_neighbors=config.get("knn:n_neighbors", 5),
                        weights=config.get("knn:weights", "uniform"),
                        algorithm=algo,
                        leaf_size=config.get("knn:leaf_size", 30) if algo in ["ball_tree", "kd_tree", "auto"] else 30,
                        p=config.get("knn:p", 2) if metric == "minkowski" else 2,
                        metric=metric,
                        n_jobs=-1
                    )

                elif model_type == "mlp":
                    lr_init = config.get("mlp:learning_rate_init", 0.001)
                    h_layers = config.get("mlp:hidden_layer_sizes", (100,))
                    hidden_layer_sizes = tuple(h_layers) if isinstance(h_layers, (list, tuple)) else (h_layers,)
                    if lr_init > 0.05: lr_init = 0.005

                    solver = config.get("mlp:solver", "adam")
                    return MLPClassifier(
                        hidden_layer_sizes=hidden_layer_sizes,
                        activation=config.get("mlp:activation", "relu"),
                        solver=solver,
                        alpha=config.get("mlp:alpha", 0.0001),
                        batch_size=config.get("mlp:batch_size", "auto"),
                        learning_rate=config.get("mlp:learning_rate", "constant"),
                        learning_rate_init=lr_init,
                        power_t=config.get("mlp:power_t", 0.5) if config.get(
                            "mlp:learning_rate") == "invscaling" else 0.5,
                        max_iter=config.get("mlp:max_iter", 200),
                        shuffle=config.get("mlp:shuffle", True),
                        tol=config.get("mlp:tol", 1e-4),
                        momentum=config.get("mlp:momentum", 0.9) if solver == "sgd" else 0.9,
                        nesterovs_momentum=config.get("mlp:nesterovs_momentum", True) if solver == "sgd" else True,
                        beta_1=config.get("mlp:beta_1", 0.9) if solver == "adam" else 0.9,
                        beta_2=config.get("mlp:beta_2", 0.999) if solver == "adam" else 0.999,
                        epsilon=config.get("mlp:epsilon", 1e-8) if solver == "adam" else 1e-8,
                        early_stopping=config.get("mlp:early_stopping", False),
                        validation_fraction=config.get("mlp:validation_fraction", 0.1),
                        n_iter_no_change=config.get("mlp:n_iter_no_change", 10),
                        random_state=seed
                    )

                elif model_type == "nb":
                    return GaussianNB(
                        var_smoothing=config.get("nb:var_smoothing", 1e-9)
                    )

            elif self.task_type in ["Regresie", "Regression"]:

                if model_type == "linear":
                    pos = config.get("linear:positive", False)
                    return LinearRegression(
                        fit_intercept=config.get("linear:fit_intercept", True),
                        copy_X=config.get("linear:copy_X", True),
                        positive=pos,
                        tol=config.get("linear:tol", 1e-6) if pos else 1e-6,
                        n_jobs=-1
                    )
                elif model_type == "ridge":
                    return Ridge(
                        alpha=config["ridge:alpha"],
                        fit_intercept=config["ridge:fit_intercept"],
                        copy_X=config["ridge:copy_X"],
                        max_iter=config["ridge:max_iter"],
                        tol=config["ridge:tol"],
                        solver=config["ridge:solver"],
                        positive=config.get("ridge:positive", False),
                        random_state=seed
                    )
                elif model_type == "lasso":
                    return Lasso(
                        alpha=config.get("lasso:alpha", 1.0),
                        fit_intercept=config.get("lasso:fit_intercept", True),
                        precompute=config.get("lasso:precompute", False),
                        max_iter=config.get("lasso:max_iter", 1000),
                        tol=config.get("lasso:tol", 1e-4),
                        positive=config.get("lasso:positive", False),
                        selection=config.get("lasso:selection", "cyclic"),
                        warm_start=config.get("lasso:warm_start", False),
                        random_state=seed
                    )
                elif model_type == "elasticnet":
                    l1_val = config.get("elasticnet:l1_ratio")
                    if l1_val is None:
                        l1_val = 0.5

                    return ElasticNet(
                        alpha=config.get("elasticnet:alpha", 1.0),
                        l1_ratio=l1_val,
                        fit_intercept=config.get("elasticnet:fit_intercept", True),
                        max_iter=int(config.get("elasticnet:max_iter", 1000)),
                        tol=config.get("elasticnet:tol", 1e-4),
                        positive=config.get("elasticnet:positive", False),
                        selection=config.get("elasticnet:selection", "cyclic"),
                        random_state=seed
                    )
                elif model_type == "sgd":
                    loss = config.get("sgd:loss", "squared_error")
                    penalty = config.get("sgd:penalty", "l2")
                    l1_val = config.get("sgd:l1_ratio")
                    if l1_val is None:
                        l1_val = 0.15

                    return SGDRegressor(
                        loss=loss,
                        penalty=penalty,
                        alpha=config.get("sgd:alpha", 0.0001),
                        l1_ratio=l1_val if penalty == "elasticnet" else 0.15,  # Acum e sigur
                        fit_intercept=config.get("sgd:fit_intercept", True),
                        max_iter=int(config.get("sgd:max_iter", 1000)),
                        tol=config.get("sgd:tol", 1e-3),
                        epsilon=config.get("sgd:epsilon", 0.1) if loss in ["huber", "epsilon_insensitive",
                                                                           "squared_epsilon_insensitive"] else 0.1,
                        learning_rate=config.get("sgd:learning_rate", "invscaling"),
                        eta0=config.get("sgd:eta0", 0.01),
                        random_state=seed
                    )
                elif model_type == "bayesian":
                    return BayesianRidge(
                        max_iter=config["bayesian:max_iter"],
                        tol=config["bayesian:tol"],
                        alpha_1=config["bayesian:alpha_1"],
                        alpha_2=config["bayesian:alpha_2"],
                        lambda_1=config["bayesian:lambda_1"],
                        lambda_2=config["bayesian:lambda_2"],
                        fit_intercept=config["bayesian:fit_intercept"],
                        copy_X=config["bayesian:copy_X"],
                        compute_score=config["bayesian:compute_score"]
                    )
                elif model_type == "huber":
                    return HuberRegressor(
                        epsilon=config["huber:epsilon"],
                        max_iter=config["huber:max_iter"],
                        alpha=config["huber:alpha"],
                        fit_intercept=config["huber:fit_intercept"],
                        tol=config["huber:tol"],
                        warm_start=config["huber:warm_start"]
                    )
                elif model_type == "rf":
                    return RandomForestRegressor(
                        n_estimators=config["rf_reg:n_estimators"],
                        criterion=config["rf_reg:criterion"],
                        max_depth=config["rf_reg:max_depth"],
                        min_samples_split=config["rf_reg:min_samples_split"],
                        min_samples_leaf=config["rf_reg:min_samples_leaf"],
                        min_weight_fraction_leaf=config["rf_reg:min_weight_fraction_leaf"],
                        max_features=config["rf_reg:max_features"],
                        max_leaf_nodes=config["rf_reg:max_leaf_nodes"],
                        min_impurity_decrease=config["rf_reg:min_impurity_decrease"],
                        bootstrap=config["rf_reg:bootstrap"],
                        oob_score=config.get("rf_reg:oob_score", False),
                        max_samples=config.get("rf_reg:max_samples", None),
                        ccp_alpha=config["rf_reg:ccp_alpha"],
                        warm_start=config["rf_reg:warm_start"],
                        n_jobs=-1,
                        random_state=seed
                    )
                elif model_type == "et_reg":
                    return ExtraTreesRegressor(
                        n_estimators=config["et_reg:n_estimators"],
                        criterion=config["et_reg:criterion"],
                        max_depth=config["et_reg:max_depth"],
                        min_samples_split=config["et_reg:min_samples_split"],
                        min_samples_leaf=config["et_reg:min_samples_leaf"],
                        min_weight_fraction_leaf=config["et_reg:min_weight_fraction_leaf"],
                        max_features=config["et_reg:max_features"],
                        max_leaf_nodes=config["et_reg:max_leaf_nodes"],
                        min_impurity_decrease=config["et_reg:min_impurity_decrease"],
                        bootstrap=config["et_reg:bootstrap"],
                        oob_score=config.get("et_reg:oob_score", False),
                        max_samples=config.get("et_reg:max_samples", None),
                        ccp_alpha=config["et_reg:ccp_alpha"],
                        warm_start=config["et_reg:warm_start"],
                        n_jobs=-1,
                        random_state=seed
                    )
                elif model_type == "gbr":
                    return GradientBoostingRegressor(
                        loss=config["gbr:loss"],
                        learning_rate=config["gbr:learning_rate"],
                        n_estimators=config["gbr:n_estimators"],
                        subsample=config["gbr:subsample"],
                        criterion=config["gbr:criterion"],
                        max_depth=config["gbr:max_depth"],
                        min_samples_split=config["gbr:min_samples_split"],
                        min_samples_leaf=config["gbr:min_samples_leaf"],
                        max_features=config["gbr:max_features"],
                        alpha=config.get("gbr:alpha", 0.9),
                        n_iter_no_change=config["gbr:n_iter_no_change"],
                        tol=config["gbr:tol"],
                        ccp_alpha=config["gbr:ccp_alpha"],
                        random_state=seed
                    )
                elif model_type == "ada_reg":
                    depth = config.get("adaboost:base_depth", 1)
                    return AdaBoostRegressor(
                        estimator=DecisionTreeClassifier(max_depth=int(depth)),
                        n_estimators=config["ada_reg:n_estimators"],
                        learning_rate=config["ada_reg:learning_rate"],
                        loss=config["ada_reg:loss"],
                        random_state=seed
                    )
                elif model_type == "hgb_reg":
                    loss = config.get("hgb_reg:loss", "squared_error")
                    return HistGradientBoostingRegressor(
                        loss=loss,
                        quantile=config.get("hgb_reg:quantile", 0.5) if loss == "quantile" else None,
                        learning_rate=config.get("hgb_reg:learning_rate", 0.1),
                        max_iter=config.get("hgb_reg:max_iter", 100),
                        random_state=seed
                    )
                elif model_type == "svr":
                    return SVR(
                        C=config["svr:C"],
                        kernel=config["svr:kernel"],
                        degree=config.get("svr:degree", 3),
                        gamma=config["svr:gamma"],
                        coef0=config.get("svr:coef0", 0.0),
                        tol=config["svr:tol"],
                        epsilon=config["svr:epsilon"],
                        shrinking=config["svr:shrinking"],
                        max_iter=config["svr:max_iter"],
                        cache_size=500
                    )
                elif model_type == "knr":
                    return KNeighborsRegressor(
                        n_neighbors=config["knr:n_neighbors"],
                        weights=config["knr:weights"],
                        algorithm=config["knr:algorithm"],
                        leaf_size=config.get("knr:leaf_size", 30),
                        p=config.get("knr:p", 2),
                        metric=config["knr:metric"],
                        n_jobs=-1
                    )
                elif model_type == "dtr":
                    return DecisionTreeRegressor(
                        criterion=config["dtr:criterion"],
                        splitter=config["dtr:splitter"],
                        max_depth=config["dtr:max_depth"],
                        min_samples_split=config["dtr:min_samples_split"],
                        min_samples_leaf=config["dtr:min_samples_leaf"],
                        min_weight_fraction_leaf=config["dtr:min_weight_fraction_leaf"],
                        max_features=config["dtr:max_features"],
                        max_leaf_nodes=config["dtr:max_leaf_nodes"],
                        min_impurity_decrease=config["dtr:min_impurity_decrease"],
                        ccp_alpha=config["dtr:ccp_alpha"],
                        random_state=seed
                    )
                elif model_type == "mlp_reg":
                    solver = config.get("mlp_reg:solver", "adam")
                    h_layers = config.get("mlp_reg:hidden_layer_sizes", (100,))
                    hidden_layer_sizes = tuple(h_layers) if isinstance(h_layers, (list, tuple)) else (h_layers,)
                    return MLPRegressor(
                        hidden_layer_sizes=hidden_layer_sizes,
                        activation=config.get("mlp_reg:activation", "relu"),
                        solver=solver,
                        learning_rate_init=config.get("mlp_reg:learning_rate_init", 0.001),
                        max_fun=config.get("mlp_reg:max_fun", 15000) if solver == "lbfgs" else 15000,
                        random_state=seed
                    )
        except Exception as e:
            print(f"\n[ERROR]")
            print(f"Failing Config: {config}")
            print(f"Error Message: {str(e)}")
            return {"fitness": 1e10, "cost": 0, "info": {}}

    def data_cleaning(self):
        """
        Automated preprocessing to ensure data integrity.
        Removes high-null features and ensures target labels are present.
        """
        if not isinstance(self.X_train, pd.DataFrame):
            self.X_train = pd.DataFrame(self.X_train)

        if not isinstance(self.X_valid, pd.DataFrame):
            self.X_valid = pd.DataFrame(self.X_valid)

        # Drop columns where more than 50% of the data is missing
        nan_threshold = 0.5
        nan_ratios = self.X_train.isna().mean()
        cols_to_keep = nan_ratios[nan_ratios <= nan_threshold].index.tolist()

        self.X_train = self.X_train[cols_to_keep]
        self.X_valid = self.X_valid[cols_to_keep]

        # Ensure no NaN values exist in the target vector (y)
        if pd.isna(self.y_train).any():
            mask_t = ~pd.isna(self.y_train)
            self.X_train, self.y_train = self.X_train[mask_t], self.y_train[mask_t]

        if pd.isna(self.y_valid).any():
            mask_v = ~pd.isna(self.y_valid)
            self.X_valid, self.y_valid = self.X_valid[mask_v], self.y_valid[mask_v]


        # Imputer for Nan values
        imputer_x = SimpleImputer(strategy='median')
        self.X_train = imputer_x.fit_transform(self.X_train)
        self.X_valid = imputer_x.transform(self.X_valid)

        scaler_x = StandardScaler()
        self.X_train = scaler_x.fit_transform(self.X_train)
        self.X_valid = scaler_x.transform(self.X_valid)

        if self.task_type in ["Clasificare", "Classification"]:
            if self.y_train.dtype == 'object' or self.y_train.dtype.name == 'category':
                le = LabelEncoder()
                self.y_train = le.fit_transform(self.y_train)
                self.y_valid = le.transform(self.y_valid)

        if self.task_type in ["Regresie", "Regression"]:
            self.y_train = self.y_train.astype(float)
            self.y_valid = self.y_valid.astype(float)

        print(f"Curățare finalizată. Rânduri train: {len(self.X_train)}")
        print(f"Curățare finalizată. Coloane păstrate: {len(cols_to_keep)}, Rânduri train: {len(self.X_train)}")

    def compute(self, config, fidelity=None):
        """
        The main evaluation entry point. It maps the 'fidelity' parameter
        to model resources (epochs or trees) and returns the fitness score.
        """
        try:
            # Instantiate the model from the search space configuration
            model = self.build_model(config)
            if model is None:
                return {"fitness": 1e10, "cost": 0}

            model_type = config.get("estimator", "unknown")
            model = self.build_model(config)

            if model is None or isinstance(model, dict):
                return model if isinstance(model, dict) else {"fitness": 1e10, "cost": 0, "info": {"No model found"}}

            if hasattr(model, 'max_iter'):
                model.set_params(max_iter=int(fidelity))

            # Define the Scikit-Learn Pipeline to automate scaling and imputation
            pipeline = Pipeline([('model', model)])
            start_time = time.time()
            # Train the pipeline on the training subset
            pipeline.fit(self.X_train, self.y_train)
            # Generate predictions on the held-out validation subset
            preds = pipeline.predict(self.X_valid)

            if self.task_type in ["Clasificare", "Classification"]:
                cost = time.time() - start_time
                return {
                    "fitness": 1.0 - accuracy_score(self.y_valid, preds),
                    "cost": cost * 1000,  # Cost measured in milliseconds
                    "info": {}
                }
            elif self.task_type in ["Regresie", "Regression"]:
                cost = time.time() - start_time
                return {
                    "fitness": 1.0 - r2_score(self.y_valid, preds),
                    "cost": cost * 1000,
                    "info": {}
                }
        except Exception as e:
            # Return a 'high-penalty' fitness score if the training fails
            return {"fitness": 1e10, "cost": 0, "info": {str(e)}}

    def train_final_model(self, best_config):
        """
        Refit the best configuration on the entire dataset (X, y)
        to produce the final production-ready model.
        """
        model = self.build_model(best_config)

        final_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        return final_pipeline.fit(self.X, self.y)
