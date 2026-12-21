# Phase 1 Report: Python, Math Foundations and Data Handling (Days 1-7)

Intern: Faizan | Teztecch 30-Day AI/ML Internship
Project: AI-Powered Intelligent Email Classification & Spam Detection System
Repository: https://github.com/faizankhantech9/email-spam-classifier

## 1. What was done
- Day 1: environment setup (Python virtual environment, VS Code, Git, GitHub)
- Day 2: modular Python script for CSV parsing and summary metrics
- Day 3: NumPy matrix operations, Euclidean distance and cosine similarity on email vectors
- Day 4: loaded and merged two real datasets (Enron-Spam and SpamAssassin) with pandas
- Day 5: cleaned the data (HTML removal, duplicates, conflicting labels, outliers) with a documented log
- Day 6: exploratory data analysis with 8 labeled charts
- Day 7: statistical profiles, hypothesis tests, correlations and Bayes' theorem

## 2. Final dataset
Emails after cleaning: 36046; spam share: 45.3%.

```
label           ham   spam    All
source                           
enron_spam    15590  14545  30135
spamassassin   4134   1777   5911
All           19724  16322  36046
```

## 3. Key statistical findings
- Median email length: 138 words for spam vs 166 for ham.
- Email length is right-skewed (skewness 1.74); a log transform reduces it to -0.26.
- The length difference between spam and ham is statistically significant (Mann-Whitney p = 9.62e-29) with an effect size of d = -0.11.
- The numeric feature most correlated with spam (Spearman) is exclaim_count (rho = 0.39).
- Bayes' theorem on words confirms that some words are far stronger spam signals than others (see reports/day07_bayes_words.csv).

## 4. Data cleaning decisions (from Day 5)
# Day 5 Cleaning Log

## 1. Starting point
- Rows loaded: 44461
- Rows per source and label:
```
label           ham   spam
source                    
enron_spam    16545  17171
spamassassin   6951   3794
```

## 2. Data type conversion
- subject and body: missing values filled with empty text, forced to string type
- date: converted to datetime; unparseable dates left as missing
- Missing dates: 11129 (25.0%). Decision: NOT imputed, because date is not used as a model feature.

## 3. Text cleaning
- Removed HTML tags, scripts and styles; decoded HTML entities
- Replaced web links with the token URL and email addresses with EMAILADDR (links are a spam signal, so the token is kept instead of deleting them)
- Collapsed repeated whitespace

## 4. Missing and empty values
- Empty subject after cleaning: 325
- Empty body after cleaning: 409
- Both empty: 51
- Decision: rows with BOTH empty are dropped (no content to learn from).
- Decision: rows with only one empty field are kept and flagged (missing_subject / missing_body); the other field still carries information.
- Combined subject + body into one text column; truncated 2187 texts to 5000 characters to keep memory use low

## 5. Duplicates
- Texts that appear in BOTH datasets: 2
- Same text with conflicting labels (spam and ham): 0 rows removed (label noise would confuse the model)
- Exact duplicate texts removed (first copy kept): 8364 {'spam': 4592, 'ham': 3772}
- Why: duplicates make results look better than they are, because the same email can land in both the training and test sets.

## 6. Outlier detection on email length (words)
- Q1 = 74 words, Q3 = 319 words, IQR upper fence = 686 words
- Long emails flagged by IQR: 2967 {'ham': 1743, 'spam': 1224}
- Emails flagged by Z-score (|z| > 3 on log of word count): 118
- Very short emails (under 3 words): 18
- Spam share among IQR-long emails: 41.3%
- Decision: outliers are NOT deleted. Long newsletters and very short messages are real emails, and length itself may help the model.
- Decision: added words_capped (word count capped at the IQR fence) for any numeric use, plus flags is_long_outlier and is_very_short.
- Decision: texts were already truncated to the character limit above, which limits the effect of extremely long emails.

## 7. Result
- Rows: 44461 before, 36046 after (8415 removed)
- Rows per source and label after cleaning:
```
label           ham   spam
source                    
enron_spam    15590  14545
spamassassin   4134   1777
```
- Spam share after cleaning: 45.3%

## 5. Limitations
- Much of the legitimate email comes from the early 2000s, so results may not match modern email.
- No standard labeled dataset exists for the email categories (Work, Personal, Promotions, Important).
- Hardware limits (4 GB RAM) restrict dataset size and model complexity.

## 6. Next phase (Days 8-14)
Reusable preprocessing and TF-IDF pipeline, then comparison of Logistic Regression, Naive Bayes, KNN, SVM and decision trees for spam detection.
