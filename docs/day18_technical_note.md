# Day 18 Technical Note: Forward Pass and Gradient Updates in a Neural Network

Intern: Faizan | Teztecch 30-Day AI/ML Internship
Project: AI-Powered Intelligent Email Classification & Spam Detection System

## 1. From perceptron to neural network
A perceptron is one neuron: it multiplies each input by a weight, adds a bias and outputs 1 if the total is above 0. It can only draw one straight line. In my test it learned the OR gate (100% accuracy) but could not learn XOR (50%). Adding one hidden layer with a non-linear activation solved XOR (100%), which is why neural networks stack layers.

## 2. The network used here
![Network diagram](../reports/figures/day18_network_diagram.png)

Input: 100 compressed word features (TF-IDF reduced with SVD) -> hidden layer: 32 neurons with ReLU -> output: 1 neuron with sigmoid, giving the probability that the email is spam.

## 3. Forward pass
```
z1 = X @ W1 + b1        (weighted sum for the hidden layer)
a1 = ReLU(z1)           (activation: negative values become 0)
z2 = a1 @ W2 + b2       (weighted sum for the output)
p  = sigmoid(z2)        (probability of spam, between 0 and 1)
L  = -mean( y*log(p) + (1-y)*log(1-p) )     (binary cross-entropy loss)
```

## 4. Backpropagation (chain rule, right to left)
```
dz2 = (p - y) / n               (sigmoid + cross-entropy simplify to this)
dW2 = a1^T @ dz2      db2 = sum(dz2)
da1 = dz2 @ W2^T                (error sent back to the hidden layer)
dz1 = da1 * ReLU'(z1)           (passes only where the neuron was active)
dW1 = X^T @ dz1       db1 = sum(dz1)
```

## 5. Gradient descent update
```
W = W - learning_rate * dW        (same for b1, b2, W2)
```
Each update moves every weight a small step in the direction that lowers the loss. Training repeats this over mini-batches of 128 emails for 40 epochs with a learning rate of 0.05.

## 6. Worked example with real numbers
```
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
```

## 7. Checking the maths
I compared the backpropagation gradients with numerical gradients computed by finite differences. The worst relative errors were: ReLU 4.1e-09, tanh 2.4e-09, sigmoid 1.2e-08. Values this small confirm the chain-rule formulas are correct.

## 8. Results on the email data
```
                                         accuracy  precision  recall      f1  roc_auc  false_pos_rate  final_train_loss  final_val_loss
model                                                                                                                                  
MLP 100-32-1 (relu)                        0.9824     0.9754  0.9861  0.9807   0.9983          0.0206            0.0406          0.0493
MLP 100-32-1 (tanh)                        0.9810     0.9737  0.9845  0.9791   0.9977          0.0220            0.0507          0.0565
MLP 100-32-1 (sigmoid)                     0.9756     0.9673  0.9792  0.9732   0.9968          0.0274            0.0730          0.0690
Logistic regression (same 100 features)    0.9760     0.9674  0.9800  0.9736   0.9965          0.0274               NaN             NaN
```
![Training curves](../reports/figures/day18_training_curves.png)

With ReLU the network reached a validation accuracy of 98.24% and an F1 of 0.9807, compared with an F1 of 0.9736 for logistic regression on the same 100 features.

## 9. Activation functions
![Activations](../reports/figures/day18_activations.png)

ReLU is cheap and does not saturate for positive values. Sigmoid and tanh flatten out for large inputs, so their derivatives become tiny and learning slows (vanishing gradients). Sigmoid is still the right choice for the final output, because it turns a score into a probability.

## 10. Limits
This network is small and written from scratch to understand the mechanics. It runs on 100 compressed features, so it cannot beat the linear models that see all 20,000 words. Days 19 and 20 use PyTorch for proper training, regularization and checkpoints.
