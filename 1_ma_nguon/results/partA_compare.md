| task                           | ours                         | reference                  | metric       |   max_abs_diff |   time_ours_s |   time_ref_s | note             |
|:-------------------------------|:-----------------------------|:---------------------------|:-------------|---------------:|--------------:|-------------:|:-----------------|
| Logistic nhị phân, lambda=0.0  | IRLS (7 vòng)                | sklearn lbfgs              | hệ số        |       2.00e-09 |      1.88e-03 |     1.06e-02 |                  |
| Logistic nhị phân, lambda=1.0  | IRLS (6 vòng)                | sklearn lbfgs              | hệ số        |       2.20e-09 |      3.14e-03 |     5.42e-03 |                  |
| Logistic nhị phân, lambda=10.0 | IRLS (6 vòng)                | sklearn lbfgs              | hệ số        |       1.64e-09 |      3.28e-03 |     6.23e-03 |                  |
| Softmax K=4, lambda=1          | GD+Armijo (62 vòng)          | SciPy L-BFGS-B             | xác suất     |       1.40e-07 |      6.02e-02 |     4.04e-02 |                  |
| Softmax K=4, lambda=1          | GD+Armijo (62 vòng)          | sklearn multinomial        | xác suất     |       1.30e-07 |      6.02e-02 |     2.48e-02 |                  |
| GLM bernoulli                  | IRLS chung (4 vòng)          | statsmodels GLM            | hệ số        |       4.38e-13 |      8.97e-04 |     2.10e-03 |                  |
| GLM bernoulli                  | IRLS chung                   | statsmodels GLM            | sai số chuẩn |       3.47e-17 |    nan        |   nan        |                  |
| GLM bernoulli                  | IRLS chung                   | statsmodels GLM            | deviance     |       2.27e-13 |    nan        |   nan        |                  |
| GLM poisson                    | IRLS chung (5 vòng)          | statsmodels GLM            | hệ số        |       2.94e-12 |      7.42e-04 |     1.84e-03 |                  |
| GLM poisson                    | IRLS chung                   | statsmodels GLM            | sai số chuẩn |       1.96e-12 |    nan        |   nan        |                  |
| GLM poisson                    | IRLS chung                   | statsmodels GLM            | deviance     |       0.00e+00 |    nan        |   nan        |                  |
| GLM gaussian                   | IRLS chung (2 vòng)          | statsmodels GLM            | hệ số        |       3.33e-16 |      2.41e-04 |     1.12e-03 |                  |
| GLM gaussian                   | IRLS chung                   | statsmodels GLM            | sai số chuẩn |       2.08e-17 |    nan        |   nan        |                  |
| GLM gaussian                   | IRLS chung                   | statsmodels GLM            | deviance     |       2.27e-13 |    nan        |   nan        |                  |
| Platt scaling                  | IRLS 1 chiều                 | sklearn LogisticRegression | (A, B)       |       1.19e-10 |    nan        |   nan        |                  |
| Hồi quy đẳng trương            | PAVA                         | sklearn IsotonicRegression | giá trị khớp |       5.55e-17 |    nan        |   nan        |                  |
| Temperature scaling            | Newton theo u=1/T (T=1.7343) | SciPy minimize_scalar      | T            |       5.03e-08 |    nan        |   nan        |                  |
| log-sum-exp                    | ổn định = 1000.313262        | ngây thơ = inf             | giá trị      |       0.00e+00 |    nan        |   nan        | ngây thơ tràn số |