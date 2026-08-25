import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH


def get_classification_space():
    cs = CS.ConfigurationSpace()

    estimator = CSH.CategoricalHyperparameter("estimator", [
        "rf", "et", "gb", "hgb", "adaboost", "svm",  "knn",
        "lr",  "mlp", "dt", "nb"
    ])

    cs.add(estimator)

    """ 
        Logistic Regression 
        Hyperparameters: C, L1_ratio, dual, tol, fit_intercept, intercept_scalling, class_weight,
                        random_state, solver, max_iter, verbose, warm_start, n_jobs
        Constrains: l1_ratio => solver = 'saga' and penalty = 'elasticnet'
                    dual = true <=> solver = 'liblinear' and penaly = 'l2'
    """
    lr_C = CSH.UniformFloatHyperparameter("lr:C", 0.01, 100.0, log=True)
    lr_tol = CSH.UniformFloatHyperparameter("lr:tol", 1e-6, 1e-1, log=True)
    lr_fit_intercept = CSH.CategoricalHyperparameter("lr:fit_intercept", (True, False))
    lr_intercept_scaling = CSH.UniformFloatHyperparameter("lr:intercept_scaling", 0.1, 10.0)
    lr_max_iter = CSH.UniformIntegerHyperparameter("lr:max_iter", 100, 2000)

    lr_solver = CSH.CategoricalHyperparameter("lr:solver", ["liblinear", "saga", "lbfgs"])
    lr_penalty = CSH.CategoricalHyperparameter("lr:penalty", ["l1", "l2", "elasticnet"])

    lr_dual = CSH.CategoricalHyperparameter("lr:dual", [True, False])
    lr_l1_ratio = CSH.UniformFloatHyperparameter("lr:l1_ratio", 0.0, 1.0)
    lr_class_weight = CSH.CategoricalHyperparameter("lr:class_weight", ["balanced", "none"])

    cs.add([
        lr_C, lr_tol, lr_fit_intercept, lr_intercept_scaling,
        lr_max_iter, lr_solver, lr_penalty, lr_dual,
        lr_l1_ratio, lr_class_weight
    ])

    for p in [lr_C, lr_tol, lr_fit_intercept, lr_intercept_scaling, lr_max_iter,
              lr_solver, lr_penalty, lr_class_weight]:
        cs.add_condition(CS.EqualsCondition(p, estimator, "lr"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(lr_l1_ratio, lr_solver, "saga"),
        CS.EqualsCondition(lr_l1_ratio, lr_penalty, "elasticnet")
    ))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(lr_dual, lr_solver, "liblinear"),
        CS.EqualsCondition(lr_dual, lr_penalty, "l2")
    ))

    """
        Random Forest Classifier
        Hyperparameters: n_estimators, criterion', max_depth, min_samples_split, 
                        min_samples_leaf, min_weight_fraction_leaf, max_features, 
                        max_leaf_nodes, min_impurity_decrease, bootstrap, oob_score,
                        n_jobs, random_state, verbose, warm_start, class_weight,
                        ccp_alpha, max_samples, monotonic_cst
        Conditions: boostrap = True and oob_score 
                    boostrap = True and max_samples
    """

    rf_n = CSH.UniformIntegerHyperparameter("rf:n_estimators", 10, 500)
    rf_criterion = CSH.CategoricalHyperparameter("rf:criterion", ["gini", "entropy", "log_loss"])
    rf_max_depth = CSH.UniformIntegerHyperparameter("rf:max_depth", 1, 100, default_value=20)
    rf_min_split = CSH.UniformIntegerHyperparameter("rf:min_samples_split", 2, 20)
    rf_min_leaf = CSH.UniformIntegerHyperparameter("rf:min_samples_leaf", 1, 20)
    rf_min_weight = CSH.UniformFloatHyperparameter("rf:min_weight_fraction_leaf", 0.0, 0.5)
    rf_max_features = CSH.CategoricalHyperparameter("rf:max_features", ["sqrt", "log2", None])
    rf_max_leaf_nodes = CSH.UniformIntegerHyperparameter("rf:max_leaf_nodes", 10, 1000, default_value=500)
    rf_min_impurity = CSH.UniformFloatHyperparameter("rf:min_impurity_decrease", 0.0, 0.5)
    rf_bootstrap = CSH.CategoricalHyperparameter("rf:bootstrap", [True, False])
    rf_oob = CSH.CategoricalHyperparameter("rf:oob_score", [True, False])
    rf_max_samples = CSH.UniformFloatHyperparameter("rf:max_samples", 0.1, 0.99, default_value=0.8)
    rf_class_weight = CSH.CategoricalHyperparameter("rf:class_weight", ["balanced", "balanced_subsample", "none"])
    rf_ccp = CSH.UniformFloatHyperparameter("rf:ccp_alpha", 0.0, 0.1)

    cs.add([
        rf_n, rf_criterion, rf_max_depth, rf_min_split, rf_min_leaf,
        rf_min_weight, rf_max_features, rf_max_leaf_nodes, rf_min_impurity,
        rf_bootstrap, rf_oob, rf_max_samples, rf_class_weight, rf_ccp
    ])

    params_rf = [rf_n, rf_criterion, rf_max_depth, rf_min_split, rf_min_leaf,
                 rf_min_weight, rf_max_features, rf_max_leaf_nodes, rf_min_impurity,
                 rf_bootstrap, rf_class_weight, rf_ccp]

    for p in params_rf:
        cs.add_condition(CS.EqualsCondition(p, estimator, "rf"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(rf_oob, estimator, "rf"),
        CS.EqualsCondition(rf_oob, rf_bootstrap, True)
    ))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(rf_max_samples, estimator, "rf"),
        CS.EqualsCondition(rf_max_samples, rf_bootstrap, True)
    ))

    """
        Extra Trees Classifier
        Hyperparameters: n_estimators, criterion', max_depth, min_samples_split, 
                        min_samples_leaf, min_weight_fraction_leaf, max_features, 
                        max_leaf_nodes, min_impurity_decrease, bootstrap, oob_score,
                        n_jobs, random_state, verbose, warm_start, class_weight,
                        ccp_alpha, max_samples, monotonic_cst
        Conditions: boostrap = True and oob_score 
                    boostrap = True and max_samples
    """
    et_n = CSH.UniformIntegerHyperparameter("et:n_estimators", 10, 500)
    et_criterion = CSH.CategoricalHyperparameter("et:criterion", ["gini", "entropy", "log_loss"])
    et_max_depth = CSH.UniformIntegerHyperparameter("et:max_depth", 1, 100, default_value=20)
    et_min_split = CSH.UniformIntegerHyperparameter("et:min_samples_split", 2, 20)
    et_min_leaf = CSH.UniformIntegerHyperparameter("et:min_samples_leaf", 1, 20)
    et_min_weight = CSH.UniformFloatHyperparameter("et:min_weight_fraction_leaf", 0.0, 0.5)
    et_max_features = CSH.CategoricalHyperparameter("et:max_features", ["sqrt", "log2", None])
    et_max_leaf_nodes = CSH.UniformIntegerHyperparameter("et:max_leaf_nodes", 10, 1000, default_value=500)
    et_min_impurity = CSH.UniformFloatHyperparameter("et:min_impurity_decrease", 0.0, 0.5)
    et_bootstrap = CSH.CategoricalHyperparameter("et:bootstrap", [True, False])
    et_oob = CSH.CategoricalHyperparameter("et:oob_score", [True, False])
    et_max_samples = CSH.UniformFloatHyperparameter("et:max_samples", 0.1, 0.99, default_value=0.8)
    et_class_weight = CSH.CategoricalHyperparameter("et:class_weight", ["balanced", "balanced_subsample", "none"])
    et_ccp = CSH.UniformFloatHyperparameter("et:ccp_alpha", 0.0, 0.1)

    cs.add([
        et_n, et_criterion, et_max_depth, et_min_split, et_min_leaf,
        et_min_weight, et_max_features, et_max_leaf_nodes, et_min_impurity,
        et_bootstrap, et_oob, et_max_samples, et_class_weight, et_ccp
    ])

    params_et = [et_n, et_criterion, et_max_depth, et_min_split, et_min_leaf,
                 et_min_weight, et_max_features, et_max_leaf_nodes, et_min_impurity,
                 et_bootstrap, et_class_weight, et_ccp]

    for p in params_et:
        cs.add_condition(CS.EqualsCondition(p, estimator, "et"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(et_oob, estimator, "et"),
        CS.EqualsCondition(et_oob, et_bootstrap, True)
    ))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(et_max_samples, estimator, "et"),
        CS.EqualsCondition(et_max_samples, et_bootstrap, True)
    ))

    """
        Gradient Boosting Classifier
        Hyperparameters: loss, learning_rate, n_estimators, subsample, criterion, 
                        min_samples_split, min_samples_leaf, min_weight_fraction_leaf, 
                        max_depth, min_impurity_decrease, init, random_state, max_features,
                        verbose, max_leaf_nodes, warm_start, validation_fraction,
                        n_iter_no_change, tol, ccp_alpha
        Conditions: 
    """
    gb_loss = CSH.CategoricalHyperparameter("gb:loss", ["log_loss", "exponential"])
    gb_lr = CSH.UniformFloatHyperparameter("gb:learning_rate", 0.001, 0.5, log=True)
    gb_n = CSH.UniformIntegerHyperparameter("gb:n_estimators", 50, 1000)
    gb_subsample = CSH.UniformFloatHyperparameter("gb:subsample", 0.5, 1.0)
    gb_criterion = CSH.CategoricalHyperparameter("gb:criterion", ["friedman_mse", "squared_error"])
    gb_max_depth = CSH.UniformIntegerHyperparameter("gb:max_depth", 1, 50)
    gb_min_split = CSH.UniformIntegerHyperparameter("gb:min_samples_split", 2, 20)
    gb_min_leaf = CSH.UniformIntegerHyperparameter("gb:min_samples_leaf", 1, 20)
    gb_min_weight = CSH.UniformFloatHyperparameter("gb:min_weight_fraction_leaf", 0.0, 0.5)
    gb_max_features = CSH.CategoricalHyperparameter("gb:max_features", ["sqrt", "log2", None])
    gb_max_leaf_nodes = CSH.UniformIntegerHyperparameter("gb:max_leaf_nodes", 2, 1000, default_value=100)
    gb_min_impurity = CSH.UniformFloatHyperparameter("gb:min_impurity_decrease", 0.0, 0.5)
    gb_ccp = CSH.UniformFloatHyperparameter("gb:ccp_alpha", 0.0, 0.1)
    gb_tol = CSH.UniformFloatHyperparameter("gb:tol", 1e-5, 1e-1, log=True)
    gb_n_iter = CSH.UniformIntegerHyperparameter("gb:n_iter_no_change", 5, 20)
    gb_val_fraction = CSH.UniformFloatHyperparameter("gb:validation_fraction", 0.1, 0.3)

    cs.add([
        gb_loss, gb_lr, gb_n, gb_subsample, gb_criterion,
        gb_max_depth, gb_min_split, gb_min_leaf, gb_min_weight,
        gb_max_features, gb_max_leaf_nodes, gb_min_impurity,
        gb_ccp, gb_tol, gb_n_iter, gb_val_fraction
    ])

    params_gb = [gb_loss, gb_lr, gb_n, gb_subsample, gb_criterion, gb_max_depth,
                 gb_min_split, gb_min_leaf, gb_min_weight, gb_max_features,
                 gb_max_leaf_nodes, gb_min_impurity, gb_ccp, gb_tol, gb_n_iter, gb_val_fraction]

    for p in params_gb:
        cs.add_condition(CS.EqualsCondition(p, estimator, "gb"))

    """
        Ada Boost Classifier
        Hypeparameters: estimator, n_estimators, learning_rate, random_state
        Conditions:
    """

    ada_n = CSH.UniformIntegerHyperparameter("adaboost:n_estimators", 50, 500)
    ada_lr = CSH.UniformFloatHyperparameter("adaboost:learning_rate", 0.01, 2.0, log=True)
    ada_depth = CSH.UniformIntegerHyperparameter("adaboost:base_depth", 1, 10)
    cs.add([ada_n, ada_lr, ada_depth])

    params_ada = [ada_n, ada_lr, ada_depth]
    for p in params_ada:
        cs.add_condition(CS.EqualsCondition(p, estimator, "adaboost"))

    """
        Hist Gradient Boosting Classifier
        Hyperparameters:loss,learning_rate, max_iter, max_leaf_nodes, max_depth, min_samples_leaf, 
                        l2_regularization, max_features, max_bins, categorical_features, 
                        monotonic_cst, interaction_cst, warm_start, early_stopping, 
                        scoring, validation_fraction, n_iter_no_change, tol, 
                        verbose, random_state, class_weight
        Conditions:    
    """

    hgb_loss = CSH.CategoricalHyperparameter("hgb:loss", ["log_loss", "exponential"])
    hgb_lr = CSH.UniformFloatHyperparameter("hgb:learning_rate", 0.01, 1.0, log=True)
    hgb_iter = CSH.UniformIntegerHyperparameter("hgb:max_iter", 50, 500)
    hgb_leaf = CSH.UniformIntegerHyperparameter("hgb:max_leaf_nodes", 10, 255)
    hgb_depth = CSH.UniformIntegerHyperparameter("hgb:max_depth", 1, 50, default_value=10)
    hgb_min_leaf = CSH.UniformIntegerHyperparameter("hgb:min_samples_leaf", 1, 100)
    hgb_l2 = CSH.UniformFloatHyperparameter("hgb:l2_regularization", 0.0, 10.0)
    hgb_features = CSH.UniformFloatHyperparameter("hgb:max_features", 0.1, 1.0)
    hgb_bins = CSH.UniformIntegerHyperparameter("hgb:max_bins", 10, 255)
    hgb_early = CSH.CategoricalHyperparameter("hgb:early_stopping", [True, False, "auto"])
    hgb_val_frac = CSH.UniformFloatHyperparameter("hgb:validation_fraction", 0.1, 0.2)
    hgb_n_iter = CSH.UniformIntegerHyperparameter("hgb:n_iter_no_change", 5, 20)
    hgb_tol = CSH.UniformFloatHyperparameter("hgb:tol", 1e-9, 1e-3, log=True)
    hgb_class_weight = CSH.CategoricalHyperparameter("hgb:class_weight", ["balanced", "none"])

    cs.add([
        hgb_loss, hgb_lr, hgb_iter, hgb_leaf, hgb_depth, hgb_min_leaf,
        hgb_l2, hgb_features, hgb_bins, hgb_early, hgb_val_frac,
        hgb_n_iter, hgb_tol, hgb_class_weight
    ])

    params_hgb = [hgb_loss, hgb_lr, hgb_iter, hgb_leaf, hgb_depth, hgb_min_leaf,
                  hgb_l2, hgb_features, hgb_bins, hgb_early, hgb_val_frac,
                  hgb_n_iter, hgb_tol, hgb_class_weight]

    for p in params_hgb:
        cs.add_condition(CS.EqualsCondition(p, estimator, "hgb"))

    """
        SVC (Support Vector Classifier)
        Hyperparameters: C, kernel, degree, gamma, coef0, shrinking, probability, tol,
                         cache_size, class_weight, verbose, max_iter, decision_function_shape, 
                         break_ties, random_state
        Conditions: kernel = 'poly' and degree
                    kernel = 'poly' or 'sigmoid' => coef0
    """
    svm_C = CSH.UniformFloatHyperparameter("svm:C", 0.01, 100.0, log=True)
    svm_kernel = CSH.CategoricalHyperparameter("svm:kernel", ["linear", "poly", "rbf", "sigmoid"])
    svm_degree = CSH.UniformIntegerHyperparameter("svm:degree", 2, 5, default_value=3)
    svm_gamma = CSH.CategoricalHyperparameter("svm:gamma", ["scale", "auto"])
    svm_coef0 = CSH.UniformFloatHyperparameter("svm:coef0", 0.0, 10.0)
    svm_shrinking = CSH.CategoricalHyperparameter("svm:shrinking", [True, False])
    svm_tol = CSH.UniformFloatHyperparameter("svm:tol", 1e-5 * 0.99, 1e-1, log=True)
    svm_class_weight = CSH.CategoricalHyperparameter("svm:class_weight", ["balanced", "none"])
    svm_decision_shape = CSH.CategoricalHyperparameter("svm:decision_function_shape", ["ovr", "ovo"])
    svm_break_ties = CSH.CategoricalHyperparameter("svm:break_ties", [True, False])
    svm_max_iter = CSH.UniformIntegerHyperparameter("svm:max_iter", 10, 5000, default_value=50)

    cs.add([
        svm_C, svm_kernel, svm_degree, svm_gamma, svm_coef0,
        svm_shrinking, svm_tol, svm_class_weight,
        svm_decision_shape, svm_break_ties, svm_max_iter
    ])

    params_svm = [svm_C, svm_kernel, svm_gamma, svm_shrinking, svm_tol,
                  svm_class_weight, svm_decision_shape, svm_break_ties, svm_max_iter]
    for p in params_svm:
        cs.add_condition(CS.EqualsCondition(p, estimator, "svm"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(svm_degree, estimator, "svm"),
        CS.EqualsCondition(svm_degree, svm_kernel, "poly")
    ))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(svm_coef0, estimator, "svm"),
        CS.OrConjunction(
            CS.EqualsCondition(svm_coef0, svm_kernel, "poly"),
            CS.EqualsCondition(svm_coef0, svm_kernel, "sigmoid")
        )
    ))

    """
        KNeighbors Classifier
        Hyperparameters: n_neighbors, weights, algorithm, leaf_size, p, metric, metric_params, n_jobs
        Conditions: metric = 'minkowski' and p
                    algorithm = 'ball_tree' or 'kd_tree' or 'auto' and leaf_size
    """

    knn_k = CSH.UniformIntegerHyperparameter("knn:n_neighbors", 1, 50, default_value=5)
    knn_weights = CSH.CategoricalHyperparameter("knn:weights", ["uniform", "distance"])
    knn_algo = CSH.CategoricalHyperparameter("knn:algorithm", ["auto", "ball_tree", "kd_tree", "brute"])
    knn_leaf = CSH.UniformIntegerHyperparameter("knn:leaf_size", 10, 100, default_value=30)
    knn_p = CSH.UniformIntegerHyperparameter("knn:p", 1, 5, default_value=2)
    knn_metric = CSH.CategoricalHyperparameter("knn:metric", ["minkowski", "manhattan", "euclidean", "chebyshev"])

    cs.add([knn_k, knn_weights, knn_algo, knn_leaf, knn_p, knn_metric])

    params_knn = [knn_k, knn_weights, knn_algo, knn_metric]
    for p in params_knn:
        cs.add_condition(CS.EqualsCondition(p, estimator, "knn"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(knn_p, estimator, "knn"),
        CS.EqualsCondition(knn_p, knn_metric, "minkowski")
    ))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(knn_leaf, estimator, "knn"),
        CS.OrConjunction(
            CS.EqualsCondition(knn_leaf, knn_algo, "ball_tree"),
            CS.EqualsCondition(knn_leaf, knn_algo, "kd_tree"),
            CS.EqualsCondition(knn_leaf, knn_algo, "auto")
        )
    ))

    """
        Gaussian Naive Bayes
        Hyperparameters: var_smoothing
        Conditions:
    """
    nb_smoothing = CSH.UniformFloatHyperparameter(
        "nb:var_smoothing", 1e-11, 1e-1, default_value=1e-9, log=True
    )

    cs.add_hyperparameter(nb_smoothing)

    cs.add_condition(CS.EqualsCondition(nb_smoothing, estimator, "nb"))

    """
        Decision Tree Classifier
        Hyperparameters: criterion, splitter, max_depth, min_samples_split, min_samples_leaf, 
                        min_weight_fraction_leaf, max_features, random_state, max_leaf_nodes, 
                        min_impurity_decrease, class_weight, ccp_alpha, monotonic_cst
        Conditions:
    """

    dt_criterion = CSH.CategoricalHyperparameter("dt:criterion", ["gini", "entropy", "log_loss"])
    dt_splitter = CSH.CategoricalHyperparameter("dt:splitter", ["best", "random"])
    dt_max_depth = CSH.UniformIntegerHyperparameter("dt:max_depth", 1, 100, default_value=20)
    dt_min_split = CSH.UniformIntegerHyperparameter("dt:min_samples_split", 2, 20)
    dt_min_leaf = CSH.UniformIntegerHyperparameter("dt:min_samples_leaf", 1, 20)
    dt_min_weight = CSH.UniformFloatHyperparameter("dt:min_weight_fraction_leaf", 0.0, 0.5)
    dt_max_features = CSH.CategoricalHyperparameter("dt:max_features", ["sqrt", "log2", None])
    dt_max_leaf_nodes = CSH.UniformIntegerHyperparameter("dt:max_leaf_nodes", 2, 1000, default_value=500)
    dt_min_impurity = CSH.UniformFloatHyperparameter("dt:min_impurity_decrease", 0.0, 0.5)
    dt_class_weight = CSH.CategoricalHyperparameter("dt:class_weight", ["balanced", "none"])
    dt_ccp = CSH.UniformFloatHyperparameter("dt:ccp_alpha", 0.0, 0.1)

    cs.add([
        dt_criterion, dt_splitter, dt_max_depth, dt_min_split, dt_min_leaf,
        dt_min_weight, dt_max_features, dt_max_leaf_nodes, dt_min_impurity,
        dt_class_weight, dt_ccp
    ])

    params_dt = [dt_criterion, dt_splitter, dt_max_depth, dt_min_split, dt_min_leaf,
                 dt_min_weight, dt_max_features, dt_max_leaf_nodes, dt_min_impurity,
                 dt_class_weight, dt_ccp]

    for p in params_dt:
        cs.add_condition(CS.EqualsCondition(p, estimator, "dt"))

    """
        Multi-layer Perceptron Classifier
        Hyperparameters: hidden_layer_sizes, activation, solver, alpha, batch_size, learning_rate,
                        learning_rate_init, power_t, max_iter, shuffle, random_state, tol, verbose, 
                        warm_start, momentum, nesterovs_momentum, early_stopping, validation_fraction, 
                        beta_1, beta_2, epsilon, n_iter_no_change, max_fun
        Conditions: solver = 'sgd' and momentum 
                    solver = 'sgd' and nesterovs_momentum
                    solver = 'adam' and beta1 and beta2 and epsilon
                    learning_rate = 'invscaling' and power_t
    """
    mlp_hidden = CSH.CategoricalHyperparameter("mlp:hidden_layer_sizes",
                                               [(50,), (100,), (50, 50), (100, 50)])
    mlp_activation = CSH.CategoricalHyperparameter("mlp:activation", ["tanh", "relu", "logistic", "identity"])
    mlp_solver = CSH.CategoricalHyperparameter("mlp:solver", ["adam", "sgd", "lbfgs"])
    mlp_alpha = CSH.UniformFloatHyperparameter("mlp:alpha", 1e-6, 1e-1, log=True)
    mlp_batch = CSH.CategoricalHyperparameter("mlp:batch_size", ["auto", 32, 64, 128])
    mlp_lr_type = CSH.CategoricalHyperparameter("mlp:learning_rate", ["constant", "invscaling", "adaptive"])
    mlp_lr_init = CSH.UniformFloatHyperparameter("mlp:learning_rate_init", 1e-4, 1e-1, log=True)
    mlp_power_t = CSH.UniformFloatHyperparameter("mlp:power_t", 0.1, 0.9)  # pentru invscaling
    mlp_max_iter = CSH.UniformIntegerHyperparameter("mlp:max_iter", 100, 500)
    mlp_tol = CSH.UniformFloatHyperparameter("mlp:tol", 1e-5 * 0.99, 1e-2, log=True)
    mlp_shuffle = CSH.CategoricalHyperparameter("mlp:shuffle", [True, False])
    mlp_momentum = CSH.UniformFloatHyperparameter("mlp:momentum", 0.0, 0.99)
    mlp_nesterov = CSH.CategoricalHyperparameter("mlp:nesterovs_momentum", [True, False])
    mlp_beta1 = CSH.UniformFloatHyperparameter("mlp:beta_1", 0.8, 0.999)
    mlp_beta2 = CSH.UniformFloatHyperparameter("mlp:beta_2", 0.9, 0.9999)
    mlp_eps = CSH.UniformFloatHyperparameter("mlp:epsilon", 1e-9, 1e-6, log=True)
    mlp_early = CSH.CategoricalHyperparameter("mlp:early_stopping", [True, False])
    mlp_val_frac = CSH.UniformFloatHyperparameter("mlp:validation_fraction", 0.1, 0.2)
    mlp_n_iter = CSH.UniformIntegerHyperparameter("mlp:n_iter_no_change", 5, 20)

    cs.add([
        mlp_hidden, mlp_activation, mlp_solver, mlp_alpha, mlp_batch,
        mlp_lr_type, mlp_lr_init, mlp_power_t, mlp_max_iter, mlp_tol,
        mlp_shuffle, mlp_momentum, mlp_nesterov, mlp_beta1, mlp_beta2,
        mlp_eps, mlp_early, mlp_val_frac, mlp_n_iter
    ])

    params_mlp = [mlp_hidden, mlp_activation, mlp_solver, mlp_alpha, mlp_batch,
                  mlp_lr_type, mlp_lr_init, mlp_max_iter, mlp_tol, mlp_shuffle,
                  mlp_early, mlp_val_frac, mlp_n_iter]
    for p in params_mlp:
        cs.add_condition(CS.EqualsCondition(p, estimator, "mlp"))

    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_momentum, estimator, "mlp"),
                                       CS.EqualsCondition(mlp_momentum, mlp_solver, "sgd")))
    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_nesterov, estimator, "mlp"),
                                       CS.EqualsCondition(mlp_nesterov, mlp_solver, "sgd")))

    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_beta1, estimator, "mlp"),
                                       CS.EqualsCondition(mlp_beta1, mlp_solver, "adam")))
    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_beta2, estimator, "mlp"),
                                       CS.EqualsCondition(mlp_beta2, mlp_solver, "adam")))
    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_eps, estimator, "mlp"),
                                       CS.EqualsCondition(mlp_eps, mlp_solver, "adam")))

    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_power_t, estimator, "mlp"),
                                       CS.EqualsCondition(mlp_power_t, mlp_lr_type, "invscaling")))
    return cs


def get_regression_space():
    cs = CS.ConfigurationSpace()

    estimator = CSH.CategoricalHyperparameter("estimator", [
        "linear", "ridge", "lasso", "elasticnet", "sgd", "bayesian",
        "huber", "rf", "et_reg", "gbr", "ada_reg", "hgb_reg", "svr", "knr", "dtr", "mlp_reg"
    ])
    cs.add(estimator)

    """
        Linear Regressor
        Hyperparameters: fit_intercept, copy_X, tol, n_jobs, positive
        Conditions: positive = True and tol
    """
    lin_fit_intercept = CSH.CategoricalHyperparameter("linear:fit_intercept", [True, False])
    lin_copy_X = CSH.CategoricalHyperparameter("linear:copy_X", [True, False])
    lin_positive = CSH.CategoricalHyperparameter("linear:positive", [True, False])
    lin_tol = CSH.UniformFloatHyperparameter("linear:tol", 1e-9, 1e-3, default_value=1e-6, log=True)

    cs.add([lin_fit_intercept, lin_copy_X, lin_positive, lin_tol])

    params_lin = [lin_fit_intercept, lin_copy_X, lin_positive]
    for p in params_lin:
        cs.add_condition(CS.EqualsCondition(p, estimator, "linear"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(lin_tol, estimator, "linear"),
        CS.EqualsCondition(lin_tol, lin_positive, True)
    ))

    """
        Ridge
        Hyperparameters: alpha, fit_intercept, copy_X, max_iter, tol, solver, positive, random_state
        Conditions: positive = True and solver = 'lbfgs'
                    positive = False and solver != 'lbfgs'
    """

    rid_alpha = CSH.UniformFloatHyperparameter("ridge:alpha", 0.01, 100.0, log=True)
    rid_fit_intercept = CSH.CategoricalHyperparameter("ridge:fit_intercept", [True, False])
    rid_copy_X = CSH.CategoricalHyperparameter("ridge:copy_X", [True, False])
    rid_max_iter = CSH.UniformIntegerHyperparameter("ridge:max_iter", 50, 300, default_value=100)
    rid_tol = CSH.UniformFloatHyperparameter("ridge:tol", 1e-6, 1e-2, log=True)

    rid_solver = CSH.CategoricalHyperparameter("ridge:solver",
                                               ["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"])

    rid_positive = CSH.CategoricalHyperparameter("ridge:positive", [True, False])

    cs.add([
        rid_alpha, rid_fit_intercept, rid_copy_X, rid_max_iter,
        rid_tol, rid_solver, rid_positive
    ])

    params_rid = [rid_alpha, rid_fit_intercept, rid_copy_X, rid_max_iter, rid_tol, rid_solver]
    for p in params_rid:
        cs.add_condition(CS.EqualsCondition(p, estimator, "ridge"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(rid_positive, rid_solver, "lbfgs"),
        CS.EqualsCondition(rid_positive, estimator, "ridge")
    ))

    """
        Lasso
        Hyperparameters: alpha, fit_intercept, precompute, copy_X, max_iter,
                         tol, warm_start, positive, random_state, selection
        Conditions:
    """

    las_alpha = CSH.UniformFloatHyperparameter("lasso:alpha", 0.0001, 10.0, log=True)
    las_fit_intercept = CSH.CategoricalHyperparameter("lasso:fit_intercept", [True, False])
    las_precompute = CSH.CategoricalHyperparameter("lasso:precompute", [True, False, 'auto'])
    las_copy_X = CSH.CategoricalHyperparameter("lasso:copy_X", [True, False])
    las_max_iter = CSH.UniformIntegerHyperparameter("lasso:max_iter", 50, 500, default_value=100)
    las_tol = CSH.UniformFloatHyperparameter("lasso:tol", 1e-6, 1e-2, log=True)
    las_positive = CSH.CategoricalHyperparameter("lasso:positive", [True, False])
    las_selection = CSH.CategoricalHyperparameter("lasso:selection", ["cyclic", "random"])
    las_warm = CSH.CategoricalHyperparameter("lasso:warm_start", [True, False])

    cs.add([
        las_alpha, las_fit_intercept, las_precompute, las_copy_X,
        las_max_iter, las_tol, las_positive, las_selection, las_warm
    ])

    params_las = [las_alpha, las_fit_intercept, las_precompute, las_copy_X,
                  las_max_iter, las_tol, las_positive, las_selection, las_warm]
    for p in params_las:
        cs.add_condition(CS.EqualsCondition(p, estimator, "lasso"))

    """
        Elastic Net
        Hyperparameters: alpha, l1_ratio, fit_intercept, precompute, max_iter, copy_X, tol,
                         warm_start, positive, random_state, selection
        Conditions:
    """

    ela_alpha = CSH.UniformFloatHyperparameter("elasticnet:alpha", 0.0001, 10.0, log=True)
    ela_l1_ratio = CSH.UniformFloatHyperparameter("elasticnet:l1_ratio", 0.0, 1.0, default_value=0.5)
    ela_fit_intercept = CSH.CategoricalHyperparameter("elasticnet:fit_intercept", [True, False])
    ela_precompute = CSH.CategoricalHyperparameter("elasticnet:precompute", [True, False, 'auto'])
    ela_max_iter = CSH.UniformIntegerHyperparameter("elasticnet:max_iter", 50, 500, default_value=100)
    ela_copy_X = CSH.CategoricalHyperparameter("elasticnet:copy_X", [True, False])
    ela_tol = CSH.UniformFloatHyperparameter("elasticnet:tol", 1e-6, 1e-2, log=True)
    ela_warm = CSH.CategoricalHyperparameter("elasticnet:warm_start", [True, False])
    ela_positive = CSH.CategoricalHyperparameter("elasticnet:positive", [True, False])
    ela_selection = CSH.CategoricalHyperparameter("elasticnet:selection", ["cyclic", "random"])

    cs.add([
        ela_alpha, ela_l1_ratio, ela_fit_intercept, ela_precompute,
        ela_max_iter, ela_copy_X, ela_tol, ela_warm, ela_positive, ela_selection
    ])

    params_ela = [ela_alpha, ela_l1_ratio, ela_fit_intercept, ela_precompute,
                  ela_max_iter, ela_copy_X, ela_tol, ela_warm, ela_positive, ela_selection]
    for p in params_ela:
        cs.add_condition(CS.EqualsCondition(p, estimator, "elasticnet"))

    """
        SGD Regressor
        Hyperparameters: loss, penalty, alpha, l1_ratio, fit_intercept, max_iter, tol1,
                         shuffle, verbose, epsilon, random_state, learning_rate',eta0, power_t, 
                         early_stopping, validation_fraction, n_iter_no_change, warm_start, average
        Condtions: penalty = 'elasticnet' and l1_ratio
                   epsilon and loss = 'huber' or 'epsilon_insensitive' or 'squared_epsilon_insensitive'
    """

    sgd_loss = CSH.CategoricalHyperparameter("sgd:loss",
                                             ["squared_error", "huber", "epsilon_insensitive",
                                              "squared_epsilon_insensitive"])
    sgd_penalty = CSH.CategoricalHyperparameter("sgd:penalty", ["l2", "l1", "elasticnet"])
    sgd_alpha = CSH.UniformFloatHyperparameter("sgd:alpha", 1e-6, 1e-1, log=True)
    sgd_l1_ratio = CSH.UniformFloatHyperparameter("sgd:l1_ratio", 0.0, 1.0, default_value=0.15)
    sgd_fit_intercept = CSH.CategoricalHyperparameter("sgd:fit_intercept", [True, False])
    sgd_max_iter = CSH.UniformIntegerHyperparameter("sgd:max_iter", 50, 500, default_value=100)
    sgd_tol = CSH.UniformFloatHyperparameter("sgd:tol", 1e-5, 1e-2, log=True)
    sgd_shuffle = CSH.CategoricalHyperparameter("sgd:shuffle", [True, False])
    sgd_epsilon = CSH.UniformFloatHyperparameter("sgd:epsilon", 0.01, 1.0, default_value=0.1)
    sgd_lr = CSH.CategoricalHyperparameter("sgd:learning_rate",
                                           ["constant", "optimal", "invscaling", "adaptive"])
    sgd_eta0 = CSH.UniformFloatHyperparameter("sgd:eta0", 1e-4, 1e-1, log=True)
    sgd_power_t = CSH.UniformFloatHyperparameter("sgd:power_t", 0.1, 0.5, default_value=0.25)
    sgd_early = CSH.CategoricalHyperparameter("sgd:early_stopping", [True, False])
    sgd_val_frac = CSH.UniformFloatHyperparameter("sgd:validation_fraction", 0.1, 0.3)
    sgd_n_iter = CSH.UniformIntegerHyperparameter("sgd:n_iter_no_change", 5, 20)
    sgd_average = CSH.CategoricalHyperparameter("sgd:average", [True, False])

    cs.add([
        sgd_loss, sgd_penalty, sgd_alpha, sgd_l1_ratio, sgd_fit_intercept,
        sgd_max_iter, sgd_tol, sgd_shuffle, sgd_epsilon, sgd_lr, sgd_eta0,
        sgd_power_t, sgd_early, sgd_val_frac, sgd_n_iter, sgd_average
    ])

    params_sgd = [sgd_loss, sgd_penalty, sgd_alpha, sgd_fit_intercept,
                  sgd_max_iter, sgd_tol, sgd_shuffle, sgd_lr, sgd_eta0,
                  sgd_power_t, sgd_early, sgd_val_frac, sgd_n_iter, sgd_average]

    for p in params_sgd:
        cs.add_condition(CS.EqualsCondition(p, estimator, "sgd"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(sgd_l1_ratio, estimator, "sgd"),
        CS.EqualsCondition(sgd_l1_ratio, sgd_penalty, "elasticnet")
    ))
    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(sgd_epsilon, estimator, "sgd"),
        CS.OrConjunction(
            CS.EqualsCondition(sgd_epsilon, sgd_loss, "huber"),
            CS.EqualsCondition(sgd_epsilon, sgd_loss, "epsilon_insensitive"),
            CS.EqualsCondition(sgd_epsilon, sgd_loss, "squared_epsilon_insensitive")
        )
    ))

    """
        Bayesian Ridge
        Hyperparameters: max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, alpha_init, 
                         lambda_init, compute_score, fit_intercept, copy_X, verbose
        Conditions:
    """

    br_max_iter = CSH.UniformIntegerHyperparameter("bayesian:max_iter", 100, 1000, default_value=300)
    br_tol = CSH.UniformFloatHyperparameter("bayesian:tol", 1e-5, 1e-2, log=True)
    br_alpha_1 = CSH.UniformFloatHyperparameter("bayesian:alpha_1", 1e-8, 1e-4, log=True)
    br_alpha_2 = CSH.UniformFloatHyperparameter("bayesian:alpha_2", 1e-8, 1e-4, log=True)
    br_lambda_1 = CSH.UniformFloatHyperparameter("bayesian:lambda_1", 1e-8, 1e-4, log=True)
    br_lambda_2 = CSH.UniformFloatHyperparameter("bayesian:lambda_2", 1e-8, 1e-4, log=True)
    br_fit_intercept = CSH.CategoricalHyperparameter("bayesian:fit_intercept", [True, False])
    br_copy_X = CSH.CategoricalHyperparameter("bayesian:copy_X", [True, False])
    br_compute_score = CSH.CategoricalHyperparameter("bayesian:compute_score", [True, False])

    cs.add([
        br_max_iter, br_tol, br_alpha_1, br_alpha_2,
        br_lambda_1, br_lambda_2, br_fit_intercept,
        br_copy_X, br_compute_score
    ])

    params_br = [br_max_iter, br_tol, br_alpha_1, br_alpha_2, br_lambda_1,
                 br_lambda_2, br_fit_intercept, br_copy_X, br_compute_score]

    for p in params_br:
        cs.add_condition(CS.EqualsCondition(p, estimator, "bayesian"))

    """
        Huber Regressor
        Hyperparameters: epsilon, max_iter, alpha, warm_start, fit_intercept, tol
        Conditions:
    """

    hub_epsilon = CSH.UniformFloatHyperparameter("huber:epsilon", 1.0, 3.0, default_value=1.35)
    hub_max_iter = CSH.UniformIntegerHyperparameter("huber:max_iter", 100, 1000, default_value=100)
    hub_alpha = CSH.UniformFloatHyperparameter("huber:alpha", 1e-6, 1e-1, log=True)
    hub_fit_intercept = CSH.CategoricalHyperparameter("huber:fit_intercept", [True, False])
    hub_tol = CSH.UniformFloatHyperparameter("huber:tol", 1e-6, 1e-3, log=True)
    hub_warm = CSH.CategoricalHyperparameter("huber:warm_start", [True, False])

    cs.add([
        hub_epsilon, hub_max_iter, hub_alpha, hub_fit_intercept, hub_tol, hub_warm
    ])

    params_hub = [hub_epsilon, hub_max_iter, hub_alpha, hub_fit_intercept, hub_tol, hub_warm]
    for p in params_hub:
        cs.add_condition(CS.EqualsCondition(p, estimator, "huber"))

    """
        Random Forest Regressor
        Hyperparameters: n_estimators, criterion', max_depth, min_samples_split, 
                        min_samples_leaf, min_weight_fraction_leaf, max_features, 
                        max_leaf_nodes, min_impurity_decrease, bootstrap, oob_score,
                        n_jobs, random_state, verbose, warm_start, ccp_alpha, max_samples, monotonic_cst
        Conditions: boostrap = True and oob_score 
                    boostrap = True and max_samples  
    """

    rf_reg_n = CSH.UniformIntegerHyperparameter("rf_reg:n_estimators", 10, 500)
    rf_reg_criterion = CSH.CategoricalHyperparameter("rf_reg:criterion",
                                                     ["squared_error", "absolute_error", "friedman_mse", "poisson"])
    rf_reg_max_depth = CSH.UniformIntegerHyperparameter("rf_reg:max_depth", 1, 100, default_value=20)
    rf_reg_min_split = CSH.UniformIntegerHyperparameter("rf_reg:min_samples_split", 2, 20)
    rf_reg_min_leaf = CSH.UniformIntegerHyperparameter("rf_reg:min_samples_leaf", 1, 20)
    rf_reg_min_weight = CSH.UniformFloatHyperparameter("rf_reg:min_weight_fraction_leaf", 0.0, 0.5)
    rf_reg_max_features = CSH.CategoricalHyperparameter("rf_reg:max_features", ["sqrt", "log2", None, 1.0])
    rf_reg_max_leaf_nodes = CSH.UniformIntegerHyperparameter("rf_reg:max_leaf_nodes", 10, 1000, default_value=500)
    rf_reg_min_impurity = CSH.UniformFloatHyperparameter("rf_reg:min_impurity_decrease", 0.0, 0.5)
    rf_reg_bootstrap = CSH.CategoricalHyperparameter("rf_reg:bootstrap", [True, False])
    rf_reg_oob = CSH.CategoricalHyperparameter("rf_reg:oob_score", [True, False])
    rf_reg_max_samples = CSH.UniformFloatHyperparameter("rf_reg:max_samples", 0.1, 0.99, default_value=0.8)
    rf_reg_ccp = CSH.UniformFloatHyperparameter("rf_reg:ccp_alpha", 0.0, 0.1)
    rf_reg_warm = CSH.CategoricalHyperparameter("rf_reg:warm_start", [True, False])

    cs.add([
        rf_reg_n, rf_reg_criterion, rf_reg_max_depth, rf_reg_min_split, rf_reg_min_leaf,
        rf_reg_min_weight, rf_reg_max_features, rf_reg_max_leaf_nodes, rf_reg_min_impurity,
        rf_reg_bootstrap, rf_reg_oob, rf_reg_max_samples, rf_reg_ccp, rf_reg_warm
    ])

    params_rf_reg = [rf_reg_n, rf_reg_criterion, rf_reg_max_depth, rf_reg_min_split,
                     rf_reg_min_leaf, rf_reg_min_weight, rf_reg_max_features,
                     rf_reg_max_leaf_nodes, rf_reg_min_impurity, rf_reg_bootstrap, rf_reg_ccp, rf_reg_warm]

    for p in params_rf_reg:
        cs.add_condition(CS.EqualsCondition(p, estimator, "rf"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(rf_reg_oob, estimator, "rf"),
        CS.EqualsCondition(rf_reg_oob, rf_reg_bootstrap, True)
    ))
    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(rf_reg_max_samples, estimator, "rf"),
        CS.EqualsCondition(rf_reg_max_samples, rf_reg_bootstrap, True)
    ))

    """
        Extra Trees Regressor
        Hyperparameters: n_estimators, criterion', max_depth, min_samples_split, 
                        min_samples_leaf, min_weight_fraction_leaf, max_features, 
                        max_leaf_nodes, min_impurity_decrease, bootstrap, oob_score,
                        n_jobs, random_state, verbose, warm_start, ccp_alpha, max_samples, monotonic_cst
        Conditions: boostrap = True and oob_score 
                    boostrap = True and max_samples  
    """

    et_reg_n = CSH.UniformIntegerHyperparameter("et_reg:n_estimators", 10, 500)
    et_reg_criterion = CSH.CategoricalHyperparameter("et_reg:criterion",
                                                     ["squared_error", "absolute_error", "friedman_mse", "poisson"])
    et_reg_max_depth = CSH.UniformIntegerHyperparameter("et_reg:max_depth", 1, 100, default_value=20)
    et_reg_min_split = CSH.UniformIntegerHyperparameter("et_reg:min_samples_split", 2, 20)
    et_reg_min_leaf = CSH.UniformIntegerHyperparameter("et_reg:min_samples_leaf", 1, 20)
    et_reg_min_weight = CSH.UniformFloatHyperparameter("et_reg:min_weight_fraction_leaf", 0.0, 0.5)
    et_reg_max_features = CSH.CategoricalHyperparameter("et_reg:max_features", ["sqrt", "log2", None, 1.0])
    et_reg_max_leaf_nodes = CSH.UniformIntegerHyperparameter("et_reg:max_leaf_nodes", 10, 1000, default_value=500)
    et_reg_min_impurity = CSH.UniformFloatHyperparameter("et_reg:min_impurity_decrease", 0.0, 0.5)
    et_reg_bootstrap = CSH.CategoricalHyperparameter("et_reg:bootstrap", [True, False])
    et_reg_oob = CSH.CategoricalHyperparameter("et_reg:oob_score", [True, False])
    et_reg_max_samples = CSH.UniformFloatHyperparameter("et_reg:max_samples", 0.1, 0.99, default_value=0.8)
    et_reg_ccp = CSH.UniformFloatHyperparameter("et_reg:ccp_alpha", 0.0, 0.1)
    et_reg_warm = CSH.CategoricalHyperparameter("et_reg:warm_start", [True, False])

    cs.add([
        et_reg_n, et_reg_criterion, et_reg_max_depth, et_reg_min_split, et_reg_min_leaf,
        et_reg_min_weight, et_reg_max_features, et_reg_max_leaf_nodes, et_reg_min_impurity,
        et_reg_bootstrap, et_reg_oob, et_reg_max_samples, et_reg_ccp, et_reg_warm
    ])

    params_et_reg = [et_reg_n, et_reg_criterion, et_reg_max_depth, et_reg_min_split,
                     et_reg_min_leaf, et_reg_min_weight, et_reg_max_features,
                     et_reg_max_leaf_nodes, et_reg_min_impurity, et_reg_ccp, et_reg_warm]

    for p in params_et_reg:
        cs.add_condition(CS.EqualsCondition(p, estimator, "et_reg"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(et_reg_oob, estimator, "et_reg"),
        CS.EqualsCondition(et_reg_oob, et_reg_bootstrap, True)
    ))
    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(et_reg_max_samples, estimator, "et_reg"),
        CS.EqualsCondition(et_reg_max_samples, et_reg_bootstrap, True)
    ))

    """
        Gradient Boosting Regressor
        Hyperparameters: loss, learning_rate, n_estimators, subsample, criterion, 
                        min_samples_split, min_samples_leaf, min_weight_fraction_leaf, 
                        max_depth, min_impurity_decrease, init, random_state, max_features, alpha,
                        verbose, max_leaf_nodes, warm_start, validation_fraction,
                        n_iter_no_change, tol, ccp_alpha
        Conditions: loss = 'huber' or 'quantile' and aplha
    """

    gbr_loss = CSH.CategoricalHyperparameter("gbr:loss",
                                             ["squared_error", "absolute_error", "huber", "quantile"])
    gbr_lr = CSH.UniformFloatHyperparameter("gbr:learning_rate", 0.001, 0.5, log=True)
    gbr_n = CSH.UniformIntegerHyperparameter("gbr:n_estimators", 50, 1000)
    gbr_subsample = CSH.UniformFloatHyperparameter("gbr:subsample", 0.5, 1.0)
    gbr_criterion = CSH.CategoricalHyperparameter("gbr:criterion", ["friedman_mse", "squared_error"])
    gbr_max_depth = CSH.UniformIntegerHyperparameter("gbr:max_depth", 1, 50)
    gbr_min_split = CSH.UniformIntegerHyperparameter("gbr:min_samples_split", 2, 20)
    gbr_min_leaf = CSH.UniformIntegerHyperparameter("gbr:min_samples_leaf", 1, 20)
    gbr_max_features = CSH.CategoricalHyperparameter("gbr:max_features", ["sqrt", "log2", None])
    gbr_alpha = CSH.UniformFloatHyperparameter("gbr:alpha", 0.1, 0.9, default_value=0.9)
    gbr_n_iter = CSH.UniformIntegerHyperparameter("gbr:n_iter_no_change", 5, 20)
    gbr_tol = CSH.UniformFloatHyperparameter("gbr:tol", 1e-5, 1e-1, log=True)
    gbr_ccp = CSH.UniformFloatHyperparameter("gbr:ccp_alpha", 0.0, 0.1)

    cs.add([
        gbr_loss, gbr_lr, gbr_n, gbr_subsample, gbr_criterion,
        gbr_max_depth, gbr_min_split, gbr_min_leaf, gbr_max_features,
        gbr_alpha, gbr_n_iter, gbr_tol, gbr_ccp
    ])

    params_gbr = [gbr_loss, gbr_lr, gbr_n, gbr_subsample, gbr_criterion,
                  gbr_max_depth, gbr_min_split, gbr_min_leaf, gbr_max_features,
                  gbr_n_iter, gbr_tol, gbr_ccp]

    for p in params_gbr:
        cs.add_condition(CS.EqualsCondition(p, estimator, "gbr"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(gbr_alpha, estimator, "gbr"),
        CS.OrConjunction(
            CS.EqualsCondition(gbr_alpha, gbr_loss, "huber"),
            CS.EqualsCondition(gbr_alpha, gbr_loss, "quantile")
        )
    ))

    """
        Ada Boost Regressor
        Hyperparameters: estimator, n_estimators, learning_Rate, loss, random_state
        Conditions:
    """

    ada_reg_n = CSH.UniformIntegerHyperparameter("ada_reg:n_estimators", 50, 500)
    ada_reg_lr = CSH.UniformFloatHyperparameter("ada_reg:learning_rate", 0.01, 2.0, log=True)
    ada_reg_loss = CSH.CategoricalHyperparameter("ada_reg:loss", ["linear", "square", "exponential"])
    ada_reg_depth = CSH.UniformIntegerHyperparameter("ada_reg:base_depth", 1, 10, default_value=3)

    cs.add([ada_reg_n, ada_reg_lr, ada_reg_loss, ada_reg_depth])

    params_ada_reg = [ada_reg_n, ada_reg_lr, ada_reg_loss, ada_reg_depth]
    for p in params_ada_reg:
        cs.add_condition(CS.EqualsCondition(p, estimator, "ada_reg"))

    """
        Hist Gradient Boosting Regressor
        Hyperparameters: loss, quantile, learning_rate, max_iter, max_leaf_nodes, max_depth, min_samples_leaf, 
                        l2_regularization, max_features, max_bins, categorical_features, 
                        monotonic_cst, interaction_cst, warm_start, early_stopping, 
                        scoring, validation_fraction, n_iter_no_change, tol, verbose, random_state
        Conditions: loss = 'quantile' and quantile
    """

    hgb_reg_loss = CSH.CategoricalHyperparameter("hgb_reg:loss",
                                                 ["squared_error", "absolute_error", "gamma", "poisson", "quantile"])
    hgb_reg_quantile = CSH.UniformFloatHyperparameter("hgb_reg:quantile", 0.01, 0.99, default_value=0.5)
    hgb_reg_lr = CSH.UniformFloatHyperparameter("hgb_reg:learning_rate", 0.01, 1.0, log=True)
    hgb_reg_iter = CSH.UniformIntegerHyperparameter("hgb_reg:max_iter", 50, 500)
    hgb_reg_leaf = CSH.UniformIntegerHyperparameter("hgb_reg:max_leaf_nodes", 10, 255)
    hgb_reg_depth = CSH.UniformIntegerHyperparameter("hgb_reg:max_depth", 1, 50, default_value=10)
    hgb_reg_min_leaf = CSH.UniformIntegerHyperparameter("hgb_reg:min_samples_leaf", 1, 100)
    hgb_reg_l2 = CSH.UniformFloatHyperparameter("hgb_reg:l2_regularization", 0.0, 10.0)
    hgb_reg_features = CSH.UniformFloatHyperparameter("hgb_reg:max_features", 0.1, 1.0)
    hgb_reg_bins = CSH.UniformIntegerHyperparameter("hgb_reg:max_bins", 10, 255)
    hgb_reg_early = CSH.CategoricalHyperparameter("hgb_reg:early_stopping", [True, False, "auto"])
    hgb_reg_warm = CSH.CategoricalHyperparameter("hgb_reg:warm_start", [True, False])
    hgb_reg_val_frac = CSH.UniformFloatHyperparameter("hgb_reg:validation_fraction", 0.1, 0.2)
    hgb_reg_n_iter = CSH.UniformIntegerHyperparameter("hgb_reg:n_iter_no_change", 5, 20)
    hgb_reg_tol = CSH.UniformFloatHyperparameter("hgb_reg:tol", 1e-9, 1e-4, log=True)

    cs.add([
        hgb_reg_loss, hgb_reg_lr, hgb_reg_iter, hgb_reg_leaf,
        hgb_reg_depth, hgb_reg_min_leaf, hgb_reg_l2, hgb_reg_features, hgb_reg_bins,
        hgb_reg_warm, hgb_reg_early, hgb_reg_val_frac, hgb_reg_n_iter, hgb_reg_tol, hgb_reg_quantile
    ])

    params_hgb_reg = [hgb_reg_loss, hgb_reg_lr, hgb_reg_iter, hgb_reg_leaf, hgb_reg_depth,
                      hgb_reg_min_leaf, hgb_reg_l2, hgb_reg_features, hgb_reg_bins,
                      hgb_reg_warm, hgb_reg_early, hgb_reg_val_frac, hgb_reg_n_iter, hgb_reg_tol]

    for p in params_hgb_reg:
        cs.add_condition(CS.EqualsCondition(p, estimator, "hgb_reg"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(hgb_reg_quantile, estimator, "hgb_reg"),
        CS.EqualsCondition(hgb_reg_quantile, hgb_reg_loss, "quantile")
    ))

    """
        Support Vector Regressor
        Hyperparameters: kernel, degree, gamma, coef0, tol, C, epsilon, shrinking, cache_size, verbose, max_iter
        Conditions: kernel = 'poly' and degree
                    kernel = 'poly' or 'sigmiod' and coef0
    """

    svr_C = CSH.UniformFloatHyperparameter("svr:C", 0.01, 100.0, log=True)
    svr_kernel = CSH.CategoricalHyperparameter("svr:kernel", ["linear", "poly", "rbf", "sigmoid"])
    svr_degree = CSH.UniformIntegerHyperparameter("svr:degree", 2, 5, default_value=3)
    svr_gamma = CSH.CategoricalHyperparameter("svr:gamma", ["scale", "auto"])
    svr_coef0 = CSH.UniformFloatHyperparameter("svr:coef0", 0.0, 10.0)
    svr_tol = CSH.UniformFloatHyperparameter("svr:tol", 1e-5, 1e-1, log=True)
    svr_epsilon = CSH.UniformFloatHyperparameter("svr:epsilon", 0.01, 1.0, default_value=0.1)
    svr_shrinking = CSH.CategoricalHyperparameter("svr:shrinking", [True, False])
    svr_max_iter = CSH.UniformIntegerHyperparameter("svr:max_iter", 10, 500, default_value=50)

    cs.add([
        svr_C, svr_kernel, svr_gamma,
        svr_tol, svr_epsilon, svr_shrinking, svr_max_iter, svr_degree, svr_coef0
    ])

    params_svr = [svr_C, svr_kernel, svr_gamma, svr_tol, svr_epsilon, svr_shrinking, svr_max_iter]
    for p in params_svr:
        cs.add_condition(CS.EqualsCondition(p, estimator, "svr"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(svr_degree, estimator, "svr"),
        CS.EqualsCondition(svr_degree, svr_kernel, "poly")
    ))
    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(svr_coef0, estimator, "svr"),
        CS.OrConjunction(
            CS.EqualsCondition(svr_coef0, svr_kernel, "poly"),
            CS.EqualsCondition(svr_coef0, svr_kernel, "sigmoid")
        )
    ))

    """
        K Neighbors Regressor
        Hyperparameters: n_neighbors, weights, algorithm, leaf_size, p, metric, metric_params, n_jobs
        Conditions: metric = 'minkowski' and p
    """

    knr_k = CSH.UniformIntegerHyperparameter("knr:n_neighbors", 1, 50, default_value=5)
    knr_weights = CSH.CategoricalHyperparameter("knr:weights", ["uniform", "distance"])
    knr_algo = CSH.CategoricalHyperparameter("knr:algorithm", ["auto", "ball_tree", "kd_tree", "brute"])
    knr_leaf = CSH.UniformIntegerHyperparameter("knr:leaf_size", 10, 100, default_value=30)
    knr_p = CSH.UniformIntegerHyperparameter("knr:p", 1, 5, default_value=2)
    knr_metric = CSH.CategoricalHyperparameter("knr:metric", ["minkowski", "manhattan", "euclidean", "chebyshev"])

    cs.add([knr_k, knr_weights, knr_algo, knr_leaf, knr_p, knr_metric])

    params_knr = [knr_k, knr_weights, knr_algo, knr_leaf, knr_metric]
    for p in params_knr:
        cs.add_condition(CS.EqualsCondition(p, estimator, "knr"))

    cs.add_condition(CS.AndConjunction(
        CS.EqualsCondition(knr_p, estimator, "knr"),
        CS.EqualsCondition(knr_p, knr_metric, "minkowski")
    ))

    """
        Decision Tree Regressor
        Hyperparameters: criterion, splitter, max_depth, min_samples_split, min_samples_leaf, 
                        min_weight_fraction_leaf, max_features, random_state, max_leaf_nodes, 
                        min_impurity_decrease, ccp_alpha, monotonic_cst
        Conditions:
    """

    dtr_criterion = CSH.CategoricalHyperparameter("dtr:criterion",
                                                  ["squared_error", "friedman_mse", "absolute_error", "poisson"])
    dtr_splitter = CSH.CategoricalHyperparameter("dtr:splitter", ["best", "random"])
    dtr_max_depth = CSH.UniformIntegerHyperparameter("dtr:max_depth", 1, 50, default_value=10)
    dtr_min_split = CSH.UniformIntegerHyperparameter("dtr:min_samples_split", 2, 20)
    dtr_min_leaf = CSH.UniformIntegerHyperparameter("dtr:min_samples_leaf", 1, 20)
    dtr_min_weight = CSH.UniformFloatHyperparameter("dtr:min_weight_fraction_leaf", 0.0, 0.5)
    dtr_max_features = CSH.CategoricalHyperparameter("dtr:max_features", ["sqrt", "log2", None])
    dtr_max_leaf_nodes = CSH.UniformIntegerHyperparameter("dtr:max_leaf_nodes", 2, 1000, default_value=100)
    dtr_min_impurity = CSH.UniformFloatHyperparameter("dtr:min_impurity_decrease", 0.0, 0.5)
    dtr_ccp = CSH.UniformFloatHyperparameter("dtr:ccp_alpha", 0.0, 0.1)

    cs.add([
        dtr_criterion, dtr_splitter, dtr_max_depth, dtr_min_split, dtr_min_leaf,
        dtr_min_weight, dtr_max_features, dtr_max_leaf_nodes, dtr_min_impurity, dtr_ccp
    ])

    params_dtr = [dtr_criterion, dtr_splitter, dtr_max_depth, dtr_min_split, dtr_min_leaf,
                  dtr_min_weight, dtr_max_features, dtr_max_leaf_nodes, dtr_min_impurity, dtr_ccp]

    for p in params_dtr:
        cs.add_condition(CS.EqualsCondition(p, estimator, "dtr"))

    """
        Multi-layer Perceptron Regressor
        Hyperparameters: loss, hidden_layer_sizes, activation, solver, alpha, batch_size,
                         learning_rate, learning_rate_init, power_t, max_iter,
                         shuffle, random_state, tol, verbose, warm_start, momentum, 
                         nesterovs_momentum, early_stopping, validation_fraction, beta_1,
                         beta_2, epsilon, n_iter_no_change, max_fun
        Conditions: solver = 'sgd' and momentum
                    solver = 'adam' and beta1 and beta2
                    solver = 'lbfgs' and max_fun
    """

    mlp_reg_hidden = CSH.CategoricalHyperparameter("mlp_reg:hidden_layer_sizes",
                                                   [(50,), (100,), (50, 50), (100, 50)])
    mlp_reg_activation = CSH.CategoricalHyperparameter("mlp_reg:activation", ["relu", "tanh", "logistic", "identity"])
    mlp_reg_solver = CSH.CategoricalHyperparameter("mlp_reg:solver", ["adam", "sgd", "lbfgs"])
    mlp_reg_alpha = CSH.UniformFloatHyperparameter("mlp_reg:alpha", 1e-6, 1e-1, log=True)
    mlp_reg_batch = CSH.CategoricalHyperparameter("mlp_reg:batch_size", ["auto", 32, 64, 128])
    mlp_reg_lr_type = CSH.CategoricalHyperparameter("mlp_reg:learning_rate", ["constant", "invscaling", "adaptive"])
    mlp_reg_lr_init = CSH.UniformFloatHyperparameter("mlp_reg:learning_rate_init", 1e-4, 1e-1, log=True)
    mlp_reg_power_t = CSH.UniformFloatHyperparameter("mlp_reg:power_t", 0.1, 0.9, default_value=0.5)
    mlp_reg_max_iter = CSH.UniformIntegerHyperparameter("mlp_reg:max_iter", 100, 500)
    mlp_reg_tol = CSH.UniformFloatHyperparameter("mlp_reg:tol", 1e-5, 1e-2, log=True)
    mlp_reg_early = CSH.CategoricalHyperparameter("mlp_reg:early_stopping", [True, False])
    mlp_reg_n_iter = CSH.UniformIntegerHyperparameter("mlp_reg:n_iter_no_change", 5, 20)
    mlp_reg_momentum = CSH.UniformFloatHyperparameter("mlp_reg:momentum", 0.0, 0.99)
    mlp_reg_nesterov = CSH.CategoricalHyperparameter("mlp_reg:nesterovs_momentum", [True, False])
    mlp_reg_beta1 = CSH.UniformFloatHyperparameter("mlp_reg:beta_1", 0.8, 0.999)
    mlp_reg_beta2 = CSH.UniformFloatHyperparameter("mlp_reg:beta_2", 0.9, 0.9999)
    mlp_reg_max_fun = CSH.UniformIntegerHyperparameter("mlp_reg:max_fun", 10000, 20000, default_value=15000)

    cs.add([
        mlp_reg_hidden, mlp_reg_activation, mlp_reg_solver, mlp_reg_alpha, mlp_reg_batch,
        mlp_reg_lr_type, mlp_reg_lr_init, mlp_reg_power_t, mlp_reg_max_iter, mlp_reg_tol,
        mlp_reg_early, mlp_reg_n_iter, mlp_reg_momentum, mlp_reg_nesterov,
        mlp_reg_beta1, mlp_reg_beta2, mlp_reg_max_fun
    ])

    params_mlp_reg = [mlp_reg_hidden, mlp_reg_activation, mlp_reg_solver, mlp_reg_alpha,
                      mlp_reg_batch, mlp_reg_lr_type, mlp_reg_lr_init, mlp_reg_max_iter,
                      mlp_reg_tol, mlp_reg_early, mlp_reg_n_iter]
    for p in params_mlp_reg:
        cs.add_condition(CS.EqualsCondition(p, estimator, "mlp_reg"))

    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_reg_momentum, estimator, "mlp_reg"),
                                       CS.EqualsCondition(mlp_reg_momentum, mlp_reg_solver, "sgd")))
    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_reg_nesterov, estimator, "mlp_reg"),
                                       CS.EqualsCondition(mlp_reg_nesterov, mlp_reg_solver, "sgd")))
    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_reg_beta1, estimator, "mlp_reg"),
                                       CS.EqualsCondition(mlp_reg_beta1, mlp_reg_solver, "adam")))
    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_reg_beta2, estimator, "mlp_reg"),
                                       CS.EqualsCondition(mlp_reg_beta2, mlp_reg_solver, "adam")))
    cs.add_condition(CS.AndConjunction(CS.EqualsCondition(mlp_reg_max_fun, estimator, "mlp_reg"),
                                       CS.EqualsCondition(mlp_reg_max_fun, mlp_reg_solver, "lbfgs")))

    return cs
