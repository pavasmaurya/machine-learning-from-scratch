import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def newton(X_bias,Y,epsilon=1e-6,max_iters=100):
    #initial cost
    J_prev=float('inf')
    #cost history
    J_history=[]
    theta_history=[]
    #initializing theta
    theta = np.zeros((X_bias.shape[1],1))
    m = X_bias.shape[0]
    for it in range(max_iters):
        h=sigmoid(X_bias.dot(theta))
        grad=(1/m)*X_bias.T.dot(h-Y)
        H=(1/m)*X_bias.T.dot(np.diag((h*(1-h)).ravel())).dot(X_bias)
        theta=theta-np.linalg.inv(H).dot(grad)
        J_curr=-(1/m)*np.sum(Y*np.log(h)+(1-Y)*np.log(1-h))
        theta_history.append(theta.ravel().copy())
        J_history.append(J_curr)
        if abs(J_curr-J_prev)<=epsilon:
            return theta, np.array(J_history), it+1,np.array(theta_history)
        J_prev=J_curr
    return theta,np.array(J_history),max_iters,np.array(theta_history)


#loading data
X=pd.read_csv("Q3_data/logisticX.csv").to_numpy()
Y=pd.read_csv("Q3_data/logisticY.csv").to_numpy()
#normalizing data
X=(X-np.mean(X,axis=0))/np.std(X,axis=0)
#adding bias term
X_bias=np.c_[np.ones((X.shape[0],1)),X]

#1.
#training 
theta, J_history, iters,theta_history = newton(X_bias, Y)
print(f"Learned parameters: {theta.ravel()}")
print(f"Number of iterations: {iters}")
print(f"Final cost: {J_history[-1]}")

#2.
#plotting decision boundary

# Plot the data points
y=Y.ravel()
plt.figure(figsize=(7, 6))
plt.scatter(X[y==0, 0], X[y==0, 1], c='red', marker='o', label='Label 0')
plt.scatter(X[y==1, 0], X[y==1, 1], c='blue', marker='x', label='Label 1')

# Decision boundary: θ0 + θ1*x1 + θ2*x2 = 0
x1_vals = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 200)
# Solve for x2: x2 = -(θ0 + θ1*x1)/θ2
x2_vals = -(theta[0] + theta[1]*x1_vals) / theta[2]

plt.plot(x1_vals, x2_vals, 'k-', linewidth=2, label="Decision Boundary")

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Logistic Regression Decision Boundary")
plt.legend()
plt.grid(True)
plt.savefig("Logistic Regression Decision Boundary.png")


