Day 16 report: boosting algorithms
Train: 25232 emails, validation: 5407 emails, 20017 features
Boosting builds trees one after another, and each new tree focuses on the emails the earlier trees got wrong.
XGBoost available: True | LightGBM available: True

1) AdaBoost: 100 decision stumps (one split each)
   AdaBoost (100 stumps): fitted in 47s
   Validation accuracy after 1 / 10 / 50 / 100 stumps: 0.646 / 0.777 / 0.821 / 0.881
   Features used by the first 10 stumps: enron, exclaim_count, enron, enron, enron, enron, enron, enron, enron, http
   Each stump is weighted by its accuracy, and misclassified emails get more weight for the next stump.

2) Gradient Boosting (scikit-learn) on the 1,500 best word features (chi-squared)
   GradientBoosting (100 trees, 1500 words): fitted in 14s
   Each new tree fits the remaining errors (gradient) of the model so far.

3) XGBoost with early stopping on validation log loss
   XGBoost: fitted in 312s
   Best number of rounds: 400 of 400 allowed

4) LightGBM with early stopping on validation log loss
   LightGBM: fitted in 60s
   Best number of rounds: 361 of 400 allowed

5) Boosting models on the validation set
                                              accuracy  precision  recall      f1  roc_auc  false_pos_rate     fit_s  predict_s
    model                                                                                                                      
    LightGBM                                    0.9854     0.9751  0.9931  0.9840   0.9990          0.0210   59.6545     0.2035
    XGBoost                                     0.9815     0.9700  0.9898  0.9798   0.9979          0.0254  311.6323     0.2785
    GradientBoosting (100 trees, 1500 words)    0.9388     0.9008  0.9718  0.9350   0.9862          0.0886   14.3656     0.0238
    AdaBoost (100 stumps)                       0.8813     0.8049  0.9739  0.8814   0.9561          0.1954   47.2502     0.6189

6) Leaderboard of every model so far (validation set, sorted by F1)
                                                     accuracy  precision  recall      f1  roc_auc  false_pos_rate     fit_s  predict_s
    model                                                                                                                             
    LinearSVC C=1.0 (all features)                     0.9904     0.9862  0.9927  0.9894   0.9987          0.0115    1.0900     0.0018
    LogisticRegression C=100 (Day 11)                  0.9900     0.9846  0.9935  0.9890   0.9987          0.0128       NaN        NaN
    LightGBM                                           0.9854     0.9751  0.9931  0.9840   0.9990          0.0210   59.6545     0.2035
    Random Forest (200 trees)                          0.9826     0.9731  0.9890  0.9810   0.9982          0.0227   42.1487     0.4747
    BernoulliNB (alpha=0.1, word present or not)       0.9815     0.9700  0.9898  0.9798   0.9970          0.0254    0.0578     0.0124
    XGBoost                                            0.9815     0.9700  0.9898  0.9798   0.9979          0.0254  311.6323     0.2785
    KNN (cosine, K=3)                                  0.9811     0.9761  0.9824  0.9792   0.9939          0.0199    0.0108     5.3806
    SVC RBF kernel C=10 (100 SVD dims, 6000 emails)    0.9797     0.9741  0.9812  0.9776   0.9973          0.0216    0.8136     0.7947
    ComplementNB (alpha=0.3)                           0.9789     0.9687  0.9853  0.9769   0.9978          0.0264    0.0200     0.0081
    MultinomialNB (alpha=0.1)                          0.9787     0.9729  0.9804  0.9766   0.9978          0.0227    0.0207     0.0088
    LinearSVC C=1 (100 SVD dims, 6000 emails)          0.9724     0.9574  0.9829  0.9700   0.9957          0.0362    0.0953     0.0040
    GradientBoosting (100 trees, 1500 words)           0.9388     0.9008  0.9718  0.9350   0.9862          0.0886   14.3656     0.0238
    Decision tree (gini depth=25)                      0.9360     0.9000  0.9661  0.9319   0.9532          0.0889   10.0522     0.0138
    AdaBoost (100 stumps)                              0.8813     0.8049  0.9739  0.8814   0.9561          0.1954   47.2502     0.6189
    GaussianNB (7 style features only)                 0.7420     0.7303  0.6823  0.7055   0.7954          0.2086    0.0177     0.0055
   Compare Random Forest with the boosting models above: boosting usually wins on accuracy,
   but the simple linear models may still be hard to beat on sparse text.

7) XGBoost top 10 features: ect, enron, hourahead, 853, pm, corp, 2001, california, cc, schedules

7) LightGBM top 10 features: enron, exclaim_count, subject, 2001, thanks, cc, 713, pm, url_count, click

Saved reports/figures/day16_boosting.png and day16_importances.png
The test set was NOT used today.