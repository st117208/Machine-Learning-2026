| model                   | best_params                                                                             |   best_cv_f1 |
|:------------------------|:----------------------------------------------------------------------------------------|-------------:|
| Случайный лес           | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 100} |       0.8817 |
| Градиентный бустинг     | {"l2_regularization": 1.0, "learning_rate": 0.1, "max_depth": 5, "max_iter": 100}       |       0.8858 |
| Логистическая регрессия | {"lr__C": 10.0, "lr__class_weight": null, "lr__penalty": "l2", "lr__solver": "lbfgs"}   |       0.8772 |
| kNN                     | {"knn__metric": "manhattan", "knn__n_neighbors": 7, "knn__weights": "uniform"}          |       0.8740 |
| SVM (RBF)               | {"svc__C": 10.0, "svc__class_weight": null, "svc__gamma": "scale"}                      |       0.8801 |