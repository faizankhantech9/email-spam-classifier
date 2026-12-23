Day 9 report: linear and polynomial regression
Target: log(1 + words in email body). Train rows: 20000, validation rows: 5407
Features come from the subject line plus the spam label. Expect a modest R2:
a subject line only partly tells you how long the email is.

1) Simple linear regression using the single best feature: subject_digit_ratio
    equation: y = 5.048 + -1.032 * subject_digit_ratio
    validation R2 = 0.005

2) Multiple linear regression (all 7 features, standardized)
           train  validation
    MAE   0.8409      0.8431
    MSE   1.1018      1.1009
    RMSE  1.0497      1.0492
    R2    0.0152      0.0105
    Standardized coefficients (bigger absolute value = stronger effect):
                          coef
    subject_chars        0.081
    subject_digit_ratio -0.078
    is_spam             -0.073
    subject_upper_ratio  0.033
    subject_question    -0.023
    subject_exclaim      0.021
    subject_words       -0.013
    MAE in log units is 0.84, so a typical prediction is off by a factor of about 2.3x in words.

3) Gradient descent from scratch (cost function = MSE)
    cost at step 1: 26.2914, after 300 steps: 1.1018
    largest difference from scikit-learn coefficients: 0.00562 (close to 0 means it matches)

4) Polynomial regression: R2 by degree
            features  train_R2   val_R2  val_RMSE
    degree                                       
    1              7    0.0152   0.0105    1.0492
    2             35    0.0306   0.0182    1.0452
    3            119    0.0498  -0.1707    1.1413
    4            329    0.0386 -18.6397    4.6745
    Best validation R2 at degree 2. If train R2 keeps rising while validation R2 stalls or drops, the model is overfitting (more on Day 10).

5) Residual analysis (validation set, multiple linear regression)
    mean residual: -0.011 (should be near 0)
    residual std: 1.049
    36.2% of predictions are within 0.5 log units of the truth

How to read the residual plots
    - Points hugging the red line in the first plot mean good predictions.
    - A shapeless cloud around 0 in the second plot is what we want; a curve or
      funnel shape means the model is missing a pattern or the error changes with size.
    - A bell-shaped histogram centred on 0 means the errors are roughly unbiased.