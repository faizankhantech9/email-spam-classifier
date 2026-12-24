Day 17 report: cross-validation, tuning, class imbalance and dataset shortcuts
Train: 25232 emails, validation: 5407 emails

1) Cross-validation: KFold vs StratifiedKFold vs grouping by dataset (logistic regression, F1)
                                                mean_f1     std  spam_pct_min  spam_pct_max
    strategy                                                                               
    KFold (5, shuffled)                          0.9847  0.0017       44.6096       46.0365
    StratifiedKFold (5)                          0.9843  0.0007       45.2744       45.2834
    GroupKFold, held-out dataset: enron_spam     0.6783     NaN       48.2649       48.2649
    GroupKFold, held-out dataset: spamassassin   0.5857     NaN       30.0628       30.0628
   Stratified folds keep the spam share equal in every fold, which matters most for imbalanced data.
   Grouped folds test on a dataset the model never trained on: a much harsher and more honest check.

2) GridSearchCV on logistic regression (12 combinations x 3 folds)
                                            mean_test_score  std_test_score
    params                                                                 
    {'C': 100, 'class_weight': None}                 0.9846          0.0013
    {'C': 100, 'class_weight': 'balanced'}           0.9845          0.0013
    {'C': 30, 'class_weight': None}                  0.9838          0.0013
    {'C': 30, 'class_weight': 'balanced'}            0.9837          0.0013
    {'C': 10, 'class_weight': None}                  0.9836          0.0012
   Best: {'C': 100, 'class_weight': None}, CV F1 0.9846, validation F1 0.9890

3) RandomizedSearchCV on LightGBM: 10 random settings x 3 folds on a 12,000-email sample
   Search took 404s
                                                                                                                                                                                     mean_test_score  std_test_score
    params                                                                                                                                                                                                          
    {'colsample_bytree': 0.2, 'learning_rate': np.float64(0.031123433867703554), 'min_child_samples': 20, 'n_estimators': 300, 'num_leaves': 63, 'reg_lambda': 0, 'subsample': 1.0}           0.9750          0.0034
    {'colsample_bytree': 0.2, 'learning_rate': np.float64(0.27991818073277003), 'min_child_samples': 20, 'n_estimators': 200, 'num_leaves': 31, 'reg_lambda': 0, 'subsample': 0.6}            0.9740          0.0049
    {'colsample_bytree': 0.3, 'learning_rate': np.float64(0.11087192361163524), 'min_child_samples': 10, 'n_estimators': 300, 'num_leaves': 31, 'reg_lambda': 1, 'subsample': 0.8}            0.9731          0.0030
    {'colsample_bytree': 0.5, 'learning_rate': np.float64(0.18778644552862608), 'min_child_samples': 50, 'n_estimators': 300, 'num_leaves': 15, 'reg_lambda': 0, 'subsample': 1.0}            0.9714          0.0029
    {'colsample_bytree': 0.5, 'learning_rate': np.float64(0.24346787027911504), 'min_child_samples': 20, 'n_estimators': 200, 'num_leaves': 31, 'reg_lambda': 1, 'subsample': 0.8}            0.9713          0.0028
   Best settings: {'colsample_bytree': 0.2, 'learning_rate': np.float64(0.031123433867703554), 'min_child_samples': 20, 'n_estimators': 300, 'num_leaves': 63, 'reg_lambda': 0, 'subsample': 1.0} (CV F1 0.9750)

   Pre- vs post-tuning (LightGBM, validation set, full training data)
                                 accuracy  precision  recall      f1  roc_auc  false_pos_rate    fit_s
    model                                                                                             
    LightGBM - Default settings    0.9810     0.9707  0.9878  0.9792   0.9982          0.0247  35.2941
    LightGBM - Tuned settings      0.9861     0.9782  0.9914  0.9848   0.9989          0.0183  62.1373
   F1 gain from tuning: +0.0056, false positive rate change: -0.0064
   Tuning used cross-validation on training data only; the validation set only compares before and after.

   Threshold table for the tuned model (validation set)
               accuracy  precision  recall      f1  false_pos_rate
    threshold                                                     
    0.3          0.9789     0.9587  0.9963  0.9772          0.0355
    0.4          0.9824     0.9674  0.9947  0.9809          0.0277
    0.5          0.9861     0.9782  0.9914  0.9848          0.0183
    0.6          0.9856     0.9825  0.9857  0.9841          0.0145
    0.7          0.9839     0.9876  0.9767  0.9821          0.0101
    0.8          0.9784     0.9924  0.9596  0.9757          0.0061
    0.9          0.9551     0.9973  0.9032  0.9479          0.0020

4) Class imbalance: keeping only 10% of the spam in train and validation (about 5% spam)
   Train: 14949 emails, 7.6% spam | Validation: 3202 emails, 7.6% spam
   A model that calls every email 'not spam' would already be 92.4% accurate, so accuracy is misleading here. Watch recall and F1.
                                 accuracy  precision  recall      f1  false_pos_rate  avg_precision
    method                                                                                         
    Plain logistic regression      0.9894     0.9730  0.8852  0.9270          0.0020         0.9802
    class_weight=balanced          0.9878     0.8868  0.9631  0.9234          0.0101         0.9779
    Random oversampling of spam    0.9881     0.8931  0.9590  0.9249          0.0095         0.9786
    SMOTE (synthetic spam)         0.9891     0.9004  0.9631  0.9307          0.0088         0.9795
   Resampling is applied to the TRAINING data only; the validation set keeps its natural imbalance.

5) Experiment: remove dataset-specific words and retest across datasets
   A classifier that guesses the DATASET picked the 600 most dataset-revealing words; with numeric tokens like years, 1925 of 20000 words are removed.
   Examples (Enron-like): ect, 2004, thanks, louise, 2005, attached, vince, th, enron, www, com, http
   Examples (SpamAssassin-like): url, emailaddr, 2002, wrote, spambayes, list, free, mailing, _______________________________________________, rpm, writes, click
                                                                     accuracy      f1  roc_auc  false_pos_rate
    train_on     test_on                      words                                                           
    enron_spam   enron_spam (validation)      all words                0.9916  0.9913   0.9995          0.0141
                                              dataset words removed    0.9830  0.9824   0.9983          0.0201
                 spamassassin (other dataset) all words                0.5469  0.5674   0.9573          0.6429
                                              dataset words removed    0.5912  0.5899   0.9231          0.5748
    spamassassin enron_spam (other dataset)   all words                0.7456  0.6910   0.8332          0.1083
                                              dataset words removed    0.7084  0.6037   0.7941          0.0598
                 spamassassin (validation)    all words                0.9853  0.9753   0.9981          0.0048
                                              dataset words removed    0.9662  0.9421   0.9961          0.0113
   Compare the rows for the same train/test pair. Lower accuracy on the SAME dataset with better numbers on the OTHER dataset
   means the model gave up some shortcuts and became more general. If nothing improves, the datasets simply differ too much.

The test set was NOT used today.