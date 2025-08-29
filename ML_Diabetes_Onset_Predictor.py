# 1. import libraries
import pandas as pd # type: ignore
from sklearn import preprocessing #sklearn is a machine learning library
import numpy as np #numpy is a numerical computing library
from sklearn.model_selection import train_test_split #train_test_split is used to split the dataset into training and testing sets
import matplotlib.pyplot as plt #matplotlib is a plotting library


#2 load the dataset
data = pd.read_csv('diabetes.csv') #load the dataset from csv file

#3. Separate the outcome (diabetes/no diabetes in Y) and the risk factors in X
#Outcome is the target variable, and the rest are features
y = data["Outcome"]
X = data.drop("Outcome", axis=1)

#4. Normalize the data
#Normalization is done to scale the features to a similar range
min_max_scaler = preprocessing.MinMaxScaler() #create a MinMaxScaler object
X = min_max_scaler.fit_transform(X) #fit and transform the data using MinMaxScaler
y = np.array(y) #convert y to a numpy array

#5. Building the Neural Network
#We need to use backward propagation to train the neural network by looking at the error and how far away from the true value it is

learning_rate = 1 #how big of a weight to add to each iteration (normally between 0.01 and 0.1)
iteration = 5000
l_range = range(0, iteration) #loops from 0 to 4999 iteration
train_loss = [] #starts an empty list to store training loss
valid_loss = [] #starts an empty list to store validation loss

class NN(object):
    def __init__(self):
        self.input = 8 #number of input features
        self.output = 1 #number of output features
        self.hidden_units = 10 #number of hidden units
        np.random.seed(1) 
        self.w1 = np.random.randn(self.input, self.hidden_units) #initialize weights for input to hidden layer
        self.w2 = np.random.randn(self.hidden_units, self.output) #initialize weights for hidden to output layer


    def forward_propagation(self, X): #forward propagation
        self.l2 = np.dot(self.w1.T, X.T) #dot product of weights and input features
        self.a2 = self.sigmoid(self.l2) #activation function for hidden layer
        self.l3 = np.dot(self.w2.T, self.a2) #output layer
        self.a3 = self.sigmoid(self.l3) #activation function for output layer
        return self.a3

    def sigmoid(self, l):
        return 1/(1+np.exp(-l))


    def loss(self, predict, y): #loss function to calculate the error
        m = y.shape[0]
        logprobs = np.multiply(np.log(predict), y) + np.multiply((1 - y), np.log(1 - predict))
        loss = - np.sum(logprobs) / m
        return loss
 
    def backward_propagation(self, X, y): #backward propagation to calculate the gradients
        predict = self.forward_propagation(X)
        m = X.shape[0]
        delta3 = predict - y
        dl3 = np.multiply(delta3, self.sigmoid_prime(self.l3))
        self.dw2 = (1/m)*np.sum(np.multiply(self.a2, dl3), axis=1).reshape(self.w2.shape)
        
        delta2 = delta3*self.w2*self.sigmoid_prime(self.l2)
        self.dw1 = (1/m)*np.dot(X.T, delta2.T)
        
    def sigmoid_prime(self, l): #derivative of the sigmoid function
        return self.sigmoid(l)*(1-self.sigmoid(l))


    def update(self, learning_rate=learning_rate): #update the weights using the gradients calculated in backward propagation
        self.w1 = self.w1 - learning_rate*self.dw1
        self.w2 = self.w2 - learning_rate*self.dw2


    def train(self, X, y, x_valid, y_valod, iteration=iteration): #train the model
        for i in range(iteration):
            y_hat = self.forward_propagation(X)
            loss = self.loss(y_hat, y)
            train_loss.append(loss)

            y_hat_valid = self.forward_propagation(x_valid)
            loss_valid = self.loss(y_hat_valid, y_valod)
            valid_loss.append(loss_valid)            
            
            self.backward_propagation(X,y)
            self.update()
           # if i%10==0:
               #print("loss: ", loss)
                
    def predict(self, X):
        y_hat = self.forward_propagation(X)
        y_hat = [1 if i[0] >= 0.5 else 0 for i in y_hat.T]
        return np.array(y_hat)
    
    def score(self, predict, y):
        cnt = np.sum(predict==y)
        return (cnt/len(y))*100
    
if __name__=='__main__': #runs the code only if this file is run directly
    train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.20,random_state=False) # split training data and testing data
    clr = NN() #initialile the model
    clr.train(train_X, train_y, test_X, test_y, iteration) # train model
    pre_y = clr.predict(test_X) # predict
    score = clr.score(pre_y, test_y) # get the accuracy score
    #print('predict: ', pre_y)
   # print('answer:', test_y)
   # print('score: ', score)
    
plt.plot(l_range, train_loss, color='orange', label='Train Loss')  # orange line
plt.plot(l_range, valid_loss, color='blue', label='Validation Loss')  # blue line
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()  # adds the legend to explain which line is which
#plt.show()

#Prepare New Data:
#new_data = np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])
#normalized_new_data = min_max_scaler.transform(new_data)
#Predict:
#prediction = clr.predict(normalized_new_data)
#print(f"Predicted probability of diabetes: {prediction[0]}")


# Append Outcome to X again for correlation calculation
data_corr = data.corr()

# Display correlation of all features with 'Outcome' Pearson Correlation
#print(data_corr['Outcome'].sort_values(ascending=False))

import seaborn as sns

plt.figure(figsize=(10, 8))
sns.heatmap(data_corr, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix of Diabetes Dataset')
plt.show()

# Bar plot of correlation with Outcome
outcome_corr = data_corr['Outcome'].drop('Outcome')  # drop Outcome vs Outcome (1.0)

outcome_corr.sort_values().plot(kind='barh', color='teal')
plt.xlabel('Correlation with Diabetes Outcome')
plt.title('Predictive Strength of Each Feature')
plt.grid(True)
plt.show()
