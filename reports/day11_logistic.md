Day 11 report: logistic regression for spam detection
Train: 25232 emails, validation: 5407 emails, 20017 features
Spam share in validation: 45.3%
Positive class = spam. Precision = of emails marked spam, how many really are. Recall = of all spam, how many we caught.

1) Sigmoid function turns a score z into a probability: 1 / (1 + e^-z)
    z=-4: 0.018, z=-2: 0.119, z=0: 0.500, z=2: 0.881, z=4: 0.982

2) Choosing the regularization strength C (smaller C = stronger regularization)
            accuracy  precision  recall      f1  roc_auc  avg_precision
    C                                                                  
    0.01      0.8445     0.8648  0.7783  0.8193   0.9146         0.8887
    0.10      0.9560     0.9507  0.9522  0.9514   0.9887         0.9863
    1.00      0.9834     0.9804  0.9829  0.9816   0.9979         0.9974
    10.00     0.9895     0.9858  0.9910  0.9884   0.9987         0.9985
    100.00    0.9900     0.9846  0.9935  0.9890   0.9987         0.9984
    Best C by validation F1: 100.0

3) Final metrics on the validation set (threshold 0.5, C=100.0)
                    value
    accuracy       0.9900
    precision      0.9846
    recall         0.9935
    f1             0.9890
    roc_auc        0.9987
    avg_precision  0.9984
    Confusion matrix: 2433 spam caught, 16 spam missed, 38 real emails wrongly marked spam, 2920 real emails correctly kept
    False positive rate: 1.28% of real emails were marked spam

4) Precision-recall tradeoff: moving the decision threshold
               precision  recall      f1  real_marked_spam  spam_missed
    threshold                                                          
    0.2           0.9714  0.9971  0.9841                72            7
    0.3           0.9768  0.9951  0.9858                58           12
    0.4           0.9819  0.9943  0.9880                45           14
    0.5           0.9846  0.9935  0.9890                38           16
    0.6           0.9874  0.9914  0.9894                31           21
    0.7           0.9885  0.9865  0.9875                28           33
    0.8           0.9893  0.9829  0.9861                26           42
    0.9           0.9945  0.9673  0.9807                13           80
    A higher threshold means fewer real emails wrongly marked spam but more spam slips through.
    For an email app, wrongly hiding a real email is usually worse, so a threshold above 0.5 is worth considering.

5) Saved reports/figures/day11_roc_pr_confusion.png

6) Performance per dataset (validation set)
                  accuracy  precision  recall      f1  roc_auc  avg_precision
    enron_spam      0.9909     0.9846  0.9968  0.9907   0.9991         0.9989
    spamassassin    0.9853     0.9847  0.9663  0.9754   0.9939         0.9924

7) Words that push an email toward SPAM: 2005, remove, 2004, mobile, money, software, investment, email, sightings, adult, click, online, sir, removed, mailings
   Words that push an email toward NOT SPAM: enron, vince, louise, thanks, attached, date, daren, 713, wrote, 2001, 2000, supplied, questions, yahoo, energy

8) A few mistakes (subjects only)
   Real emails marked spam: promotion | get a $ 25 certificate just for responding to this | same story - different spin | fw : whose needs ? ? ? ? ? ? ? ? | re : site license for power world
   Spam that was missed:    web based pharmacy overnights codeine to you | Your Membership Exchange, #441 | Your Agent in Saudi Arabia. | re : interesting | fun girl

The test set was NOT used today. It stays untouched until the final evaluation.
These scores are on older datasets, so they will look high. Do not quote them as real-world accuracy.