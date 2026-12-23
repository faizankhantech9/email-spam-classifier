# Phase 2 Report: Core Machine Learning Algorithms (Days 8-14)

Intern: Faizan | Teztecch 30-Day AI/ML Internship
Project: AI-Powered Intelligent Email Classification & Spam Detection System
Repository: https://github.com/faizankhantech9/email-spam-classifier

## 1. What was done
- Day 8: reusable preprocessing pipeline (TF-IDF, scaling, one-hot encoding) and a stratified 70/15/15 split
- Day 9: linear and polynomial regression with residual analysis (email length from subject features, R2 about 0.01)
- Day 10: Linear vs Ridge vs Lasso across alpha values (best Ridge alpha 1, validation R2 0.222)
- Day 11: logistic regression spam classifier with ROC, precision-recall and threshold analysis
- Day 12: KNN and Naive Bayes compared on accuracy and speed
- Day 13: decision trees and SVMs with tree splits and decision boundaries
- Day 14: K-Means, hierarchical clustering, PCA and a cross-dataset check

## 2. Spam classifier leaderboard (validation set)
```
                                                 accuracy  precision  recall      f1  roc_auc  false_pos_rate    fit_s  predict_s
model                                                                                                                            
LinearSVC C=1.0 (all features)                     0.9904     0.9862  0.9927  0.9894   0.9987          0.0115   1.0900     0.0018
SVC RBF kernel C=10 (100 SVD dims, 6000 emails)    0.9797     0.9741  0.9812  0.9776   0.9973          0.0216   0.8136     0.7947
LinearSVC C=1 (100 SVD dims, 6000 emails)          0.9724     0.9574  0.9829  0.9700   0.9957          0.0362   0.0953     0.0040
Decision tree (gini depth=25)                      0.9360     0.9000  0.9661  0.9319   0.9532          0.0889  10.0522     0.0138
```

## 3. Unsupervised learning
- K-Means with k = 12 (silhouette 0.078); agreement with the spam label NMI = 0.282, with the dataset of origin NMI = 0.184
- Ward hierarchical clustering agrees with K-Means at an adjusted Rand index of 0.333
- PCA to 2D keeps 9.9% of the variance of the compressed data

```
         emails  spam_pct  enron_pct
cluster                             
0          2483      63.8       69.7
1          3483      88.4       96.0
2          3247      93.0       72.8
3          3579       1.1      100.0
4           459       0.4      100.0
5          1338      99.9       98.4
6          1426       1.8       98.7
7          1693       0.8       99.9
8          1680      88.1       99.9
9          1969       0.1       99.9
10         1628      42.4       94.5
11         2247       6.8        0.8
```

## 4. Cross-dataset generalization
```
                                          test_emails  spam_pct  accuracy  precision  recall      f1  roc_auc  false_pos_rate
train_on     test_on                                                                                                         
enron_spam   enron_spam (validation)             4520      48.3    0.9916     0.9851  0.9977  0.9913   0.9995          0.0141
             spamassassin (all non-test)         5025      30.1    0.5469     0.3979  0.9881  0.5674   0.9573          0.6429
spamassassin spamassassin (validation)            887      30.1    0.9853     0.9885  0.9625  0.9753   0.9981          0.0048
             enron_spam (all non-test)          25614      48.3    0.7456     0.8354  0.5891  0.6910   0.8332          0.1083
```

## 5. Findings and limitations
- Models score very high on validation data, but the top spam and non-spam words include dataset-specific terms (names, years), so real-world accuracy will be lower.
- The cross-dataset table above measures how much performance is lost when the training and test data come from different sources.
- Hardware limits (4 GB RAM) restrict dataset size and model complexity.
- The test set is still untouched and is reserved for the final evaluation.

## 6. Next phase (Days 15-21)
Random Forest, boosting, hyperparameter tuning and class imbalance, then neural networks (run on free Google Colab).
