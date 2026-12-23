Day 14 report: unsupervised learning, PCA and a cross-dataset check
Clustering uses the 25232 training emails. Spam/ham labels are NOT used to cluster.

1) Dimensionality reduction (TruncatedSVD, the sparse-friendly form of PCA)
   Variance kept by the first components: 2: 1.7%, 10: 5.2%, 50: 12.8%, 100: 17.6%

2) Choosing the number of clusters (elbow method and silhouette score)
           inertia  silhouette
    k                         
    2   21133.5162      0.0421
    3   20559.1027      0.0407
    4   19990.9712      0.0399
    5   19642.4910      0.0498
    6   19278.1093      0.0471
    7   18932.0116      0.0530
    8   18646.7763      0.0552
    9   18388.6517      0.0625
    10  18017.7653      0.0694
    11  17827.6515      0.0731
    12  17581.8558      0.0783
   Chosen k = 12: the best silhouette among k >= 4 (k = 2 would only split ham from spam).
   Silhouette scores near 0.05 mean the clusters overlap a lot, which is normal for text.

3) K-Means segments (k = 12)
   Cluster 0: top words = just, don, like, people, good, time, ve, want
      examples: fw : i think the bottomline is - | On The Way to Telluride, On My Way 
   Cluster 1: top words = software, save, adobe, com, http, xp, best, professional
      examples: re [ 8 ] | re [ 6 ]
   Cluster 2: top words = click, free, email, mail, removed, receive, address, information
      examples: wishing you a wonderful day | hey !
   Cluster 3: top words = enron, know, attached, let, meeting, thanks, vince, questions
      examples: tiger team | re : fw : pserc nuggets related to 
   Cluster 4: top words = hourahead, hour, schedules, start, date, variances, detected, ancillary
      examples: start date : 1 / 12 / 02 ; hourahea | start date : 1 / 25 / 02 ; hourahea
   Cluster 5: top words = online, prescription, viagra, drugs, meds, medications, cialis, generic
      examples: re : fda approved drugs on the inte | re : fda approved meds brumidi cont
   Cluster 6: top words = original, sent, message, 2001, louise, subject, kitchen, fw
      examples: fw : edf mann initial margin | re : eol source code
   Cluster 7: top words = hpl, deal, meter, xls, gas, 000, 2000, nom
      examples: valero ' s february gas nominations | feb 2000 intercompany accrual varia
   Cluster 8: top words = http, com, www, info, html, php, want, site
      examples: girl on girl | fwd : pass this on ! important !
   Cluster 9: top words = ect, hou, enron, 2000, cc, vince, subject, pm
      examples: re : rabi de | re : todd hall
   Cluster 10: top words = company, market, energy, power, gas, new, price, news
      examples: capital hill gold - chgi - potentia | breaking news : abdv goes energy ep
   Cluster 11: top words = url, emailaddr, 2002, list, linux, _______________________________________________, date, users
      examples: Re: curses interface to nmh | Re: [IIU] OCTR unlicensed band chan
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

   Agreement of the clusters with the spam/ham label (NMI, 0 to 1): 0.282
   Agreement of the clusters with the dataset of origin (NMI, 0 to 1): 0.184
   If the second number is larger, the clusters mostly separate datasets/eras, not email types.

4) Hierarchical (Ward) clustering on 3,000 emails vs K-Means: adjusted Rand index = 0.333
   1.0 means identical groupings, 0 means no agreement beyond chance.

5) PCA to 2D keeps 9.9% of the variance of the compressed data
   Saved reports/figures/day14_pca_projection.png

6) Cross-dataset check: does a model trained on one dataset work on the other?
   Logistic regression on TF-IDF words only. Cross rows use every non-test email of the other dataset.
                                              test_emails  spam_pct  accuracy  precision  recall      f1  roc_auc  false_pos_rate
    train_on     test_on                                                                                                         
    enron_spam   enron_spam (validation)             4520      48.3    0.9916     0.9851  0.9977  0.9913   0.9995          0.0141
                 spamassassin (all non-test)         5025      30.1    0.5469     0.3979  0.9881  0.5674   0.9573          0.6429
    spamassassin spamassassin (validation)            887      30.1    0.9853     0.9885  0.9625  0.9753   0.9981          0.0048
                 enron_spam (all non-test)          25614      48.3    0.7456     0.8354  0.5891  0.6910   0.8332          0.1083
   A big drop from the same-dataset rows to the cross-dataset rows means the model leans on
   dataset-specific vocabulary (names, years, formats) and will generalize worse to new email.

7) Phase 2 leaderboard (validation set)
                                                     accuracy  precision  recall      f1  roc_auc  false_pos_rate    fit_s  predict_s
    model                                                                                                                            
    LinearSVC C=1.0 (all features)                     0.9904     0.9862  0.9927  0.9894   0.9987          0.0115   1.0900     0.0018
    SVC RBF kernel C=10 (100 SVD dims, 6000 emails)    0.9797     0.9741  0.9812  0.9776   0.9973          0.0216   0.8136     0.7947
    LinearSVC C=1 (100 SVD dims, 6000 emails)          0.9724     0.9574  0.9829  0.9700   0.9957          0.0362   0.0953     0.0040
    Decision tree (gini depth=25)                      0.9360     0.9000  0.9661  0.9319   0.9532          0.0889  10.0522     0.0138