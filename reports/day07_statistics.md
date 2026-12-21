# Day 7 Statistics and Probability Report

Emails analysed: 36046
```
label           ham   spam    All
source                           
enron_spam    15590  14545  30135
spamassassin   4134   1777   5911
All           19724  16322  36046
```

## 1. Statistical profile by label
Mean, median, standard deviation, variance, skewness and quartiles for each feature.
```
                         mean   median       std     variance    skew       q1        q3
feature       label                                                                     
text_words    ham     259.053  166.000   258.848    67002.187   1.654   74.000   345.000
              spam    231.815  138.000   244.875    59963.821   1.848   74.000   277.000
chars         ham    1256.516  817.000  1253.218  1570556.122   1.609  366.000  1646.250
              spam   1189.976  687.500  1278.651  1634948.782   1.757  366.000  1436.000
upper_ratio   ham       0.014    0.000     0.032        0.001   3.122    0.000     0.000
              spam      0.012    0.000     0.046        0.002   7.167    0.000     0.000
digit_ratio   ham       0.037    0.024     0.045        0.002   3.368    0.008     0.050
              spam      0.021    0.011     0.031        0.001   4.555    0.003     0.028
exclaim_count ham       0.647    0.000     3.271       10.699  10.926    0.000     0.000
              spam      2.097    1.000     3.894       15.163   5.128    0.000     3.000
url_count     ham       0.446    0.000     2.123        4.509  55.653    0.000     0.000
              spam      0.134    0.000     0.851        0.725  31.585    0.000     0.000
subject_words ham       6.293    5.000     5.358       28.712  14.800    3.000     8.000
              spam      7.837    7.000    10.203      104.091  37.061    4.000    10.000
```

## 2. Distribution shape of email length
- Mean words: 246.7 | median words: 153.0 (mean far above median means a long right tail)
- Skewness: 1.74 raw vs -0.26 after a log transform
- Normality test on log(words), sample of 5000: p = 1.21e-14 -> not exactly normal, but far closer to a bell shape than the raw counts

## 3. Do spam and ham differ in length?
- Welch t-test on log(words): p = 8.78e-26
- Mann-Whitney U test (no normality assumption): p = 9.62e-29
- Effect size (Cohen's d): -0.11 (about 0.2 small, 0.5 medium, 0.8 large; with this many emails even tiny differences get tiny p-values, so the effect size matters more)

## 4. Spam share with 95% confidence intervals
- enron_spam: 48.3% spam (95% CI 47.7% to 48.8%, n = 30135)
- spamassassin: 30.1% spam (95% CI 28.9% to 31.2%, n = 5911)
- Overall: 45.3% spam

## 5. Correlation matrices
Correlation of each feature with is_spam (Pearson with a 0/1 label is the point-biserial correlation):
```
               pearson  spearman
chars           -0.026    -0.043
digit_ratio     -0.198    -0.237
exclaim_count    0.198     0.394
subject_words    0.097     0.131
text_words      -0.054    -0.059
upper_ratio     -0.025    -0.123
url_count       -0.092    -0.178
```
Strongly correlated feature pairs (|r| > 0.8, so they carry similar information):
- text_words and chars: r = 0.97
Saved chart: reports/figures/day07_correlations.png

## 6. Probability and Bayes' theorem on words
- Prior probabilities: P(spam) = 0.453, P(ham) = 0.547
- Bayes: P(spam | word) = P(word | spam) x P(spam) / P(word)
```
          P(word|spam)  P(word|ham)  P(spam|word) Bayes  P(spam|word) direct
word                                                                        
free            0.1717       0.0760              0.6513               0.6513
click           0.1866       0.0323              0.8268               0.8268
money           0.1586       0.0280              0.8239               0.8239
offer           0.1197       0.0405              0.7097               0.7097
please          0.2732       0.3774              0.3746               0.3746
thanks          0.0611       0.2721              0.1567               0.1567
meeting         0.0089       0.1020              0.0672               0.0672
attached        0.0214       0.1546              0.1029               0.1029
url             0.0649       0.1821              0.2277               0.2277
```
- The two P(spam|word) columns match, which confirms Bayes' theorem on real data.
- Naive Bayes (Day 12) multiplies these word probabilities across all words in an email.