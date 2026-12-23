Day 12 report: KNN and Naive Bayes for spam detection
Train: 25232 emails, validation: 5407 emails
KNN and the text Naive Bayes models use the 20000 TF-IDF word features only.

1) K-Nearest Neighbors: choosing the distance metric and K
   Each validation email is compared with every training email (brute force on sparse vectors).
   cosine: 9.5 s to classify the whole validation set
   euclidean: 4.6 s to classify the whole validation set
                  accuracy  precision  recall      f1  roc_auc  false_pos_rate
    metric    k                                                               
    cosine    1     0.9754     0.9677  0.9784  0.9730   0.9757          0.0270
              3     0.9811     0.9761  0.9824  0.9792   0.9939          0.0199
              5     0.9808     0.9784  0.9792  0.9788   0.9961          0.0179
              11    0.9800     0.9760  0.9800  0.9780   0.9978          0.0199
              21    0.9789     0.9763  0.9771  0.9767   0.9976          0.0196
              51    0.9778     0.9720  0.9792  0.9756   0.9972          0.0233
    euclidean 1     0.7048     0.6055  0.9996  0.7542   0.7302          0.5392
              3     0.6127     0.5391  1.0000  0.7005   0.7304          0.7079
              5     0.5752     0.5160  1.0000  0.6808   0.7304          0.7765
              11    0.5384     0.4952  1.0000  0.6624   0.7300          0.8438
              21    0.5156     0.4832  1.0000  0.6516   0.9968          0.8854
              51    0.9665     0.9355  0.9947  0.9642   0.9975          0.0568
   Best by validation F1: cosine distance with K = 3
   Small K reacts to single odd neighbors (high variance); large K smooths too much (high bias).
   KNN has no real training step: the work happens at prediction time, which makes it slow.

2) Naive Bayes: tuning the smoothing parameter alpha (MultinomialNB on TF-IDF)
           accuracy  precision  recall      f1  roc_auc  false_pos_rate
    alpha                                                              
    0.01     0.9785     0.9740  0.9788  0.9764   0.9978          0.0216
    0.03     0.9780     0.9728  0.9788  0.9758   0.9978          0.0227
    0.10     0.9787     0.9729  0.9804  0.9766   0.9978          0.0227
    0.30     0.9784     0.9732  0.9792  0.9762   0.9978          0.0223
    1.00     0.9774     0.9747  0.9755  0.9751   0.9977          0.0210
   Best alpha by validation F1: 0.1
   Alpha adds a small count to every word so an unseen word never makes a probability zero.

3) Accuracy vs speed on the validation set
                                                  accuracy  precision  recall      f1  roc_auc  false_pos_rate   fit_s  predict_s
    model                                                                                                                        
    LogisticRegression C=100 (Day 11)               0.9900     0.9846  0.9935  0.9890   0.9987          0.0128     NaN     0.0597
    BernoulliNB (alpha=0.1, word present or not)    0.9815     0.9700  0.9898  0.9798   0.9970          0.0254  0.0387     0.0140
    KNN (cosine, K=3)                               0.9811     0.9761  0.9824  0.9792   0.9939          0.0199  0.0127     9.5008
    ComplementNB (alpha=0.3)                        0.9789     0.9687  0.9853  0.9769   0.9978          0.0264  0.0272     0.0044
    MultinomialNB (alpha=0.1)                       0.9787     0.9729  0.9804  0.9766   0.9978          0.0227  0.0166     0.0043
    GaussianNB (7 style features only)              0.7420     0.7303  0.6823  0.7055   0.7954          0.2086  0.0262     0.0049

   Multinomial Naive Bayes classifies the validation set 2228x faster than KNN (0.004 s vs 9.5 s).
   GaussianNB only sees 7 style features, so it is much weaker. Words carry most of the signal.

4) Probabilities for a few validation emails (probability of spam)
                                        subject truth  NaiveBayes  KNN  LogReg
    0       I just put my webcam on 4u hunnie=)  spam       0.997  1.0   0.978
    1  = ? iso - 8859 - 7 ? q ? = 5 b = 3 f = 5  spam       0.989  1.0   0.996
    2  smart spam control ends junk mail proble  spam       0.999  1.0   1.000
    3                    re : migration request   ham       0.000  0.0   0.000
    4              Re: Electric car an Edsel...   ham       0.486  0.0   0.009
    5                                       fyi   ham       0.000  0.0   0.000
   Naive Bayes tends to give extreme probabilities (close to 0 or 1) because it multiplies many word probabilities. KNN's probability is just the share of spam among the K neighbors.

5) Words with the strongest spam evidence: meds, cialis, pharmacy, rolex, paliourg, andmanyother, viagra, oniine, vicodin, discreet, computron, gra, xanax, erections, wiil
   Words with the strongest not-spam evidence: enron, hourahead, kaminski, variances, westdesk, mmbtu, ena, teco, ees, sitara, hpl, actuals, eol, xls, daren

Saved reports/figures/day12_knn_nb.png