Day 18 report: neural network foundations from scratch

1) Perceptron: one neuron that draws a single straight line
   OR gate accuracy: 100% (a straight line is enough)
   XOR gate accuracy: 50% (no single line separates XOR)
   Same XOR with a hidden layer (4 tanh neurons): 100%, probabilities [0.0, 1.0, 1.0, 0.0]
   Hidden layers plus non-linear activations are what let a network learn curved boundaries.

2) Activation functions saved to reports/figures/day18_activations.png
   ReLU: max(0, z), cheap and does not squash large values. Sigmoid: squashes to 0..1 (used for the output probability).
   Tanh: squashes to -1..1. Sigmoid and tanh have tiny derivatives for large |z|, which slows learning (vanishing gradients).

3) Worked example (2 inputs, 2 hidden neurons, 1 output)
    Input x = [1.0, 2.0], true label y = 1 (spam), learning rate 0.1
    Forward:  z1 = x @ W1 + b1 = [[1.0, 1.2]]
              a1 = ReLU(z1)    = [[1.0, 1.2]]
              z2 = a1 @ W2 + b2 = [[0.15]]
              p  = sigmoid(z2)  = [0.5374]  -> loss = 0.6210
    Backward: dz2 = p - y = [-0.4626]
              dW2 = a1^T @ dz2 = [[-0.4626], [-0.5551]], db2 = [-0.4626]
              dz1 = (dz2 @ W2^T) * ReLU'(z1) = [[-0.3238, 0.2313]]
              dW1 = x^T @ dz1 = [[-0.3238, 0.2313], [-0.6476, 0.4626]], db1 = [-0.3238, 0.2313]
    Update:   W = W - 0.1 * gradient for every weight and bias
    Result:   loss 0.6210 -> 0.4681 after ONE update

4) Gradient check: backpropagation vs numerical gradients (relative error)
    relu     worst relative error = 4.07e-09  (OK)
    tanh     worst relative error = 2.44e-09  (OK)
    sigmoid  worst relative error = 1.25e-08  (OK)
   Tiny errors mean the chain-rule formulas in backward() are correct.

5) Training on email features: 25232 train / 5407 validation emails, 100 compressed word features (SVD), fitted on train only
   relu: validation accuracy 0.9824 after 40 epochs
   tanh: validation accuracy 0.9810 after 40 epochs
   sigmoid: validation accuracy 0.9756 after 40 epochs

   Results on the validation set
                                             accuracy  precision  recall      f1  roc_auc  false_pos_rate  final_train_loss  final_val_loss
    model                                                                                                                                  
    MLP 100-32-1 (relu)                        0.9824     0.9754  0.9861  0.9807   0.9983          0.0206            0.0406          0.0493
    MLP 100-32-1 (tanh)                        0.9810     0.9737  0.9845  0.9791   0.9977          0.0220            0.0507          0.0565
    MLP 100-32-1 (sigmoid)                     0.9756     0.9673  0.9792  0.9732   0.9968          0.0274            0.0730          0.0690
    Logistic regression (same 100 features)    0.9760     0.9674  0.9800  0.9736   0.9965          0.0274               NaN             NaN
   Earlier on these same 100 compressed features: LinearSVC F1 0.970 and RBF SVM F1 0.978 (Day 13).
   The network is small and trained with plain gradient descent, so it is a learning exercise, not the final model.

6) Saved day18_network_diagram.png and day18_training_curves.png in reports/figures/

Saved docs/day18_technical_note.md, the technical note for submission.
The test set was NOT used today.