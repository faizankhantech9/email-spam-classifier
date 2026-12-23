Day 15 report: bagging and Random Forest
Train: 25232 emails, validation: 5407 emails, 20017 features

1) Bootstrap sampling (the 'bootstrap' in bootstrap aggregating)
   Drawing 25232 emails WITH replacement keeps on average 63.2% unique emails (theory: 63.2%).
   The other 36.8% are 'out of bag' for that tree, so each tree can be tested on emails it never saw.
   Random Forest = many deep trees, each trained on a bootstrap sample and a random subset of features at every split. The trees vote, which cancels out their individual mistakes.

2) Random Forest: more trees (OOB error needs no separate test set)
    50 trees: OOB error 0.0233, validation error 0.0185  (total fit time 12s)
   100 trees: OOB error 0.0201, validation error 0.0176  (total fit time 21s)
   150 trees: OOB error 0.0193, validation error 0.0179  (total fit time 31s)
   200 trees: OOB error 0.0183, validation error 0.0172  (total fit time 42s)
   OOB error and validation error should be close, so OOB is a free estimate of generalization.

3) Random Forest (200 trees) on the validation set
                     value
    accuracy        0.9826
    precision       0.9731
    recall          0.9890
    f1              0.9810
    roc_auc         0.9982
    false_pos_rate  0.0227
   2422 spam caught, 27 missed, 67 real emails wrongly marked spam, 2891 kept

4) Top 10 most important features (mean decrease in impurity)
                   importance
    enron              0.0284
    exclaim_count      0.0202
    2001               0.0150
    thanks             0.0133
    cc                 0.0119
    http               0.0113
    attached           0.0106
    vince              0.0104
    digit_ratio        0.0091
    2000               0.0085
   The top 10 features carry 13.9% of the importance, the top 100 carry 44.9%.
   Check this list for dataset words (names, years, enron-specific terms): they are shortcuts, not spam signals.
   Impurity importance favors features with many distinct values, so read it as a guide, not a proof.

5) Single tree vs forest vs logistic regression (validation set)
                                       accuracy  precision  recall      f1  roc_auc  false_pos_rate    fit_s  predict_s
    model                                                                                                              
    LogisticRegression C=100 (Day 11)    0.9900     0.9846  0.9935  0.9890   0.9987          0.0128      NaN        NaN
    Random Forest (200 trees)            0.9826     0.9731  0.9890  0.9810   0.9982          0.0227  42.1487     0.4747
    Decision tree (gini depth=25)        0.9360     0.9000  0.9661  0.9319   0.9532          0.0889  10.0522     0.0138
   Averaging many different trees reduces variance, so the forest should beat the single tree clearly.

Saved reports/figures/day15_rf.png. The forest is not saved to disk because it would be too large for GitHub.
The test set was NOT used today.