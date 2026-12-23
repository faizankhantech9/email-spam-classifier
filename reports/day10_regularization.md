Day 10 report: regularization and generalization
Features: 3007 (3000 subject words + 7 style features)
Train rows: 20000, validation rows: 5407

Fitting models and logging validation scores:
    Linear  alpha=0       train R2=0.399  val R2=0.172  nonzero=3007  (0.4s)
    Ridge   alpha=0.01    train R2=0.399  val R2=0.174  nonzero=3007  (0.6s)
    Ridge   alpha=0.1     train R2=0.398  val R2=0.187  nonzero=3007  (0.3s)
    Ridge   alpha=1       train R2=0.377  val R2=0.222  nonzero=3007  (0.1s)
    Ridge   alpha=10      train R2=0.267  val R2=0.204  nonzero=3007  (0.1s)
    Ridge   alpha=100     train R2=0.115  val R2=0.103  nonzero=3007  (0.0s)
    Ridge   alpha=1000    train R2=0.035  val R2=0.031  nonzero=3007  (0.0s)
    Lasso   alpha=0.0001  train R2=0.305  val R2=0.211  nonzero=1226  (3.1s)
    Lasso   alpha=0.0003  train R2=0.193  val R2=0.166  nonzero=333  (0.2s)
    Lasso   alpha=0.001   train R2=0.101  val R2=0.100  nonzero=57  (0.1s)
    Lasso   alpha=0.003   train R2=0.049  val R2=0.049  nonzero=17  (0.1s)
    Lasso   alpha=0.01    train R2=0.016  val R2=0.012  nonzero=7  (0.1s)
    Lasso   alpha=0.03    train R2=0.011  val R2=0.008  nonzero=4  (0.1s)

Full comparison table
                      train_R2  val_R2  val_RMSE     gap  nonzero_coefs
    model  alpha                                                       
    Linear 0.0000       0.3985  0.1723    0.9596  0.2262           3007
    Ridge  0.0100       0.3985  0.1744    0.9584  0.2241           3007
           0.1000       0.3976  0.1871    0.9510  0.2105           3007
           1.0000       0.3772  0.2215    0.9306  0.1556           3007
           10.0000      0.2665  0.2037    0.9413  0.0628           3007
           100.0000     0.1145  0.1025    0.9993  0.0120           3007
           1000.0000    0.0348  0.0305    1.0386  0.0043           3007
    Lasso  0.0001       0.3052  0.2108    0.9371  0.0944           1226
           0.0003       0.1933  0.1665    0.9630  0.0269            333
           0.0010       0.1010  0.1003    1.0005  0.0008             57
           0.0030       0.0490  0.0495    1.0284 -0.0005             17
           0.0100       0.0158  0.0124    1.0482  0.0034              7
           0.0300       0.0108  0.0080    1.0506  0.0027              4

Best model per family (by validation R2)
             alpha  train_R2  val_R2  val_RMSE     gap  nonzero_coefs
    model                                                            
    Lasso   0.0001    0.3052  0.2108    0.9371  0.0944           1226
    Linear  0.0000    0.3985  0.1723    0.9596  0.2262           3007
    Ridge   1.0000    0.3772  0.2215    0.9306  0.1556           3007

What to look for
    - Plain linear regression: train R2 0.399 vs validation R2 0.172. A big gap means it memorizes noise in the 3,000 word features (overfitting, high variance).
    - Ridge (L2) shrinks all coefficients; the gap closes as alpha grows, but too much alpha pushes both scores down (underfitting, high bias).
    - Lasso (L1) shrinks some coefficients to exactly 0, so it also selects features. See the nonzero_coefs column fall as alpha rises.
    - The best alpha is the one with the highest VALIDATION score, not the highest train score.

Best Lasso (alpha=0.0001) keeps 1226 features.
    Features linked to SHORTER emails: escription, nom, actuals, box, neon, penls, laptop, receive, degree, branded
    Features linked to LONGER emails:  lockergnome, stox, mentions, stock, investors, stocks, otcbb, ad, gtv, featured