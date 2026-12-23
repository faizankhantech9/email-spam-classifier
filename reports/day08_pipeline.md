Day 8 report: ML workflow, feature engineering and preprocessing pipeline

Emails loaded: 36046

1) Target label encoding
    ham -> 0, spam -> 1

2) Stratified split (70% train, 15% validation, 15% test)
   Stratified on label + dataset, so each split has the same mix.
                emails  spam_pct
    split                       
    train        25232      45.3
    validation    5407      45.3
    test          5407      45.3
   No row appears in more than one split (checked).

3) Scaling demo on the 'chars' feature (fitted on train only)
                  mean       std    min       max
    raw       1232.685  1271.046  2.000  5000.000
    standard    -0.000     1.000 -0.968     2.964
    minmax       0.246     0.254  0.000     1.000
   StandardScaler gives mean 0 and std 1; MinMaxScaler squeezes values into 0..1.
   The pipeline uses log + StandardScaler, because email lengths are heavily skewed.

4) Pipeline output
    Train matrix:      25232 x 20017
    Validation matrix: 5407 x 20017
    Test matrix:       5407 x 20017
    Features: 20000 TF-IDF words + 7 scaled numeric + 10 one-hot categories = 20017
    Sparse matrix: only 0.40% of cells are non-zero, about 25 MB in memory

5) One-hot encoded categories
    subject_style: ['all_caps', 'all_lower', 'empty', 'mixed', 'no_letters']
    length_bucket: ['long', 'medium', 'short']
    has_link: ['no', 'yes']

6) Sanity check: logistic regression on the pipeline output (validation set)
   This only proves the pipeline works end to end. Proper model comparison is Days 11-13.
                  precision    recall  f1-score   support
    
             ham     0.9858    0.9838    0.9848      2958
            spam     0.9804    0.9829    0.9816      2449
    
        accuracy                         0.9834      5407
       macro avg     0.9831    0.9833    0.9832      5407
    weighted avg     0.9834    0.9834    0.9834      5407

Why these choices
    - The pipeline is fitted on TRAIN only, then reused on validation and test.
      Fitting on all data would leak test information into training.
    - The dataset name (source) is NOT a feature: the model would learn which
      dataset an email came from instead of what makes it spam.
    - The test set stays untouched until the final evaluation.