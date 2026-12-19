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