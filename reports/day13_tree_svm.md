Day 13 report: decision tree and SVM for spam detection
Train: 25232 emails, validation: 5407 emails, 20017 features

1) Decision tree: depth, split criterion and pruning (validation scores)
    gini depth=2                       val F1=0.6662  train F1=0.6570  leaves=4  (1s)
    gini depth=4                       val F1=0.7488  train F1=0.7433  leaves=10  (2s)
    gini depth=6                       val F1=0.8353  train F1=0.8372  leaves=30  (2s)
    gini depth=10                      val F1=0.8855  train F1=0.9012  leaves=122  (4s)
    gini depth=15                      val F1=0.9140  train F1=0.9365  leaves=226  (9s)
    gini depth=25                      val F1=0.9319  train F1=0.9664  leaves=383  (10s)
    entropy depth=25                   val F1=0.9259  train F1=0.9705  leaves=460  (10s)
    gini depth=25, min leaf 10         val F1=0.9223  train F1=0.9426  leaves=289  (7s)
    gini depth=25, min leaf 50         val F1=0.8988  train F1=0.9084  leaves=181  (5s)
    gini depth=25, ccp_alpha 0.0005    val F1=0.9238  train F1=0.9364  leaves=97  (8s)
    gini depth=25, ccp_alpha 0.002     val F1=0.8889  train F1=0.8892  leaves=29  (8s)

   Full tree comparison
                                     depth  leaves  train_f1  val_f1  accuracy  roc_auc    fit_s
    setting                                                                                     
    gini depth=2                         2       4    0.6570  0.6662    0.7392   0.8001   0.8914
    gini depth=4                         4      10    0.7433  0.7488    0.8034   0.8780   1.7674
    gini depth=6                         6      30    0.8372  0.8353    0.8286   0.9206   2.3619
    gini depth=10                       10     122    0.9012  0.8855    0.8966   0.9462   4.3082
    gini depth=15                       15     226    0.9365  0.9140    0.9177   0.9520   8.7579
    gini depth=25                       25     383    0.9664  0.9319    0.9360   0.9532  10.0522
    entropy depth=25                    25     460    0.9705  0.9259    0.9308   0.9481  10.2143
    gini depth=25, min leaf 10          25     289    0.9426  0.9223    0.9269   0.9649   6.9159
    gini depth=25, min leaf 50          25     181    0.9084  0.8988    0.9070   0.9696   5.1370
    gini depth=25, ccp_alpha 0.0005     25      97    0.9364  0.9238    0.9288   0.9659   7.8614
    gini depth=25, ccp_alpha 0.002      13      29    0.8892  0.8889    0.8929   0.9465   7.8070
   Best tree by validation F1: gini depth=25
   A gap between train F1 and validation F1 means the tree memorized the training data.
   Pruning (limiting depth, leaf size or cost-complexity) trades training fit for generalization.

   Top 10 features of the best tree
                         importance
    enron                    0.2163
    exclaim_count            0.1195
    http                     0.0575
    thanks                   0.0451
    has_link_yes             0.0427
    2001                     0.0333
    subject_style_mixed      0.0317
    attached                 0.0303
    california               0.0278
    click                    0.0273

2) First splits of the tree (depth 3), the same ones drawn in day13_tree_splits.png
    |--- enron <= 0.01
    |   |--- exclaim_count <= -0.16
    |   |   |--- http <= 0.02
    |   |   |   |--- class: 0
    |   |   |--- http >  0.02
    |   |   |   |--- class: 1
    |   |--- exclaim_count >  -0.16
    |   |   |--- has_link_no <= 0.50
    |   |   |   |--- class: 0
    |   |   |--- has_link_no >  0.50
    |   |   |   |--- class: 1
    |--- enron >  0.01
    |   |--- jail <= 0.09
    |   |   |--- class: 0
    |   |--- jail >  0.09
    |   |   |--- class: 1

3) Linear SVM on all 20,017 features: choosing C
           train_f1  val_f1  accuracy  roc_auc   fit_s
    C                                                 
    0.01     0.9587  0.9568    0.9608   0.9914  0.9613
    0.10     0.9902  0.9843    0.9858   0.9983  0.9532
    1.00     0.9994  0.9894    0.9904   0.9987  1.0900
    10.00    1.0000  0.9890    0.9900   0.9983  1.5365
   Best C by validation F1: 1.0
   Margin width = 2 / ||w|| = 0.057
   5520 of 25232 training emails sit on or inside the margin or are misclassified; these act as the support vectors.
   Words pushing toward SPAM: 2005, 2004, remove, mobile, software, email, click, investment, money, http, sightings, site
   Words pushing toward NOT SPAM: enron, vince, louise, thanks, attached, 713, date, daren, supplied, questions, 2000, yahoo

4) Linear vs RBF kernel (100 compressed features, 6,000 training emails)
   100 SVD components keep 17.6% of the variance
                           accuracy      f1  roc_auc  support_vectors   fit_s  predict_s
    model                                                                               
    LinearSVC C=1            0.9724  0.9700   0.9957              NaN  0.0953     0.0040
    SVC linear kernel C=1    0.9676  0.9649   0.9948           1512.0  1.1657     0.4315
    SVC RBF kernel C=1       0.9778  0.9757   0.9968           1050.0  0.9750     1.0828
    SVC RBF kernel C=10      0.9797  0.9776   0.9973            779.0  0.8136     0.7947
   The RBF kernel can bend its boundary, but it is much slower and needs many support vectors.

5) Decision boundaries on a 2D projection (saved as day13_decision_boundaries.png)
    Decision tree (depth 6): validation accuracy in 2D = 0.715
    Logistic regression: validation accuracy in 2D = 0.676
    Linear SVM: validation accuracy in 2D = 0.672
    RBF SVM: validation accuracy in 2D = 0.712
   Two components keep only a small part of the information, so these accuracies are far below the full models. The picture shows the SHAPE of each boundary: the tree uses boxes, the linear models use a straight line, the RBF SVM bends.

6) Day 13 models compared on the validation set
                                                     accuracy  precision  recall      f1  roc_auc  false_pos_rate    fit_s  predict_s
    model                                                                                                                            
    LinearSVC C=1.0 (all features)                     0.9904     0.9862  0.9927  0.9894   0.9987          0.0115   1.0900     0.0018
    SVC RBF kernel C=10 (100 SVD dims, 6000 emails)    0.9797     0.9741  0.9812  0.9776   0.9973          0.0216   0.8136     0.7947
    LinearSVC C=1 (100 SVD dims, 6000 emails)          0.9724     0.9574  0.9829  0.9700   0.9957          0.0362   0.0953     0.0040
    Decision tree (gini depth=25)                      0.9360     0.9000  0.9661  0.9319   0.9532          0.0889  10.0522     0.0138

The test set was NOT used today.