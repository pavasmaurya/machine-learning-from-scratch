import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#cost function
def cost(Xb,theta,Y):
    m=Xb.shape[0]
    h=Xb.dot(theta)
    return (1/(2*m))*np.sum(np.square(Y-h))


#contour plot function
def contour_plot(theta_hist,J_hist,Xb,Y,filename_prefix):
    theta0_vals = np.linspace(theta_hist[:,0].min()-1, theta_hist[:,0].max()+1, 50)
    theta1_vals = np.linspace(theta_hist[:,1].min()-1, theta_hist[:,1].max()+1, 50)

    T0, T1 = np.meshgrid(theta0_vals, theta1_vals)
    J_vals = np.zeros_like(T0)

    for i in range(T0.shape[0]):
        for j in range(T0.shape[1]):
            t = np.array([[T0[i,j]],[T1[i,j]]])
            J_vals[i,j] = cost(Xb,t,Y)
        
    #3D plot
    #Plot and animate
    fig = plt.figure(figsize=(10,7))
    ax = fig.add_subplot(111, projection='3d')

    # Surface
    ax.plot_surface(T0, T1, J_vals, cmap='viridis', alpha=0.6)

    # Gradient descent path
    for i in range(len(theta_hist)):
        ax.scatter(theta_hist[i,0], theta_hist[i,1], J_hist[i],
                color="red", s=40)
        

    ax.set_xlabel("Theta0 (bias)")
    ax.set_ylabel("Theta1 (weight)")
    ax.set_zlabel("Cost J(θ)")
    ax.set_title("Gradient Descent on Cost Surface")
    plt.savefig(f"lr{filename_prefix} Gradient Descent on Cost Surface.png")

    #2D plot
    plt.figure(figsize=(8,6))
    CS = plt.contour(T0, T1, J_vals, levels=30, cmap='viridis')
    plt.clabel(CS, inline=1, fontsize=8)

    for i in range(len(theta_hist)):
        plt.scatter(theta_hist[i,0], theta_hist[i,1], color="red", s=40)
        

    plt.xlabel("Theta0 (bias)")
    plt.ylabel("Theta1 (weight)")
    plt.title("Gradient Descent Path on Contour of Cost Function")
    plt.savefig(f"lr{filename_prefix} Gradient Descent Path on Contour of Cost Function.png")


#training the model
def train(X_bias,Y,lr,epsilon,max_iters=10000):
    #initial cost
    J_prev=float('inf')
    #cost history
    J_history=[]
    theta_history=[]
    #initializing theta
    theta = np.zeros((X_bias.shape[1],1))
    for it in range(max_iters):
        h=X_bias.dot(theta)
        grad=(1/X_bias.shape[0])*X_bias.T.dot(h-Y)
        theta=theta-lr*grad
        J_curr=cost(X_bias,theta,Y)
        theta_history.append(theta.ravel().copy())
        J_history.append(J_curr)
        if abs(J_curr-J_prev)<=epsilon:
            J_history=np.array(J_history)
            theta_history=np.array(theta_history)
            return theta, J_history, it+1,theta_history
        J_prev=J_curr
    J_history=np.array(J_history)
    theta_history=np.array(theta_history)
    return theta,J_history,max_iters,theta_history

#loading data
X=pd.read_csv("Q1_data/linearX.csv").to_numpy()
Y=pd.read_csv("Q1_data/linearY.csv").to_numpy()
#adding bias term
X_bias=np.c_[np.ones((X.shape[0],1)),X]

#learning rate
learning_rates = [0.001, 0.01, 0.025,0.05, 0.1]

#stopping criteria
epsilons = [1e-2, 1e-4, 1e-6]
max_iters=10000

# Grid search
results = []
history=[]
req_indexes=[]
i=0
for lr in learning_rates:
    for eps in epsilons:
        theta, cost_hist, iters,theta_history = train(X_bias, Y, lr, eps)
        history.append({"theta_hist":theta_history,"J_hist":cost_hist})
        results.append({
            "lr": lr,
            "eps": eps,
            "iters": iters,
            "final_cost": cost_hist[-1],
            "theta0": float(theta[0]),
            "theta1": float(theta[1])
        })
        
        if lr in [0.001, 0.025, 0.1] and eps==1e-6:
            req_indexes.append(i)
        i+=1

# Print results in a table-like format
print("{:<10}{:<12}{:<12}{:<12}{:<12}{:<12}".format("LR","Epsilon","Iters","Final Cost","Theta0","Theta1"))
for r in results:
    print("{:<10}{:<12}{:<12}{:<12.6f}{:<12.6f}{:<12.6f}".format(r["lr"], r["eps"], r["iters"], r["final_cost"], r["theta0"], r["theta1"]))

#1.
#taking the best result
best = min(results, key=lambda r: r["final_cost"])  # lowest cost run
theta, J_history, iters,theta_history = train(X_bias, Y, best["lr"], best["eps"])
print(f"\nBest Parameters: Learning Rate = {best['lr']}, Epsilon = {best['eps']}, Iterations = {best['iters']}, Final Cost = {best['final_cost']:.6f}")

#2.
#Plot 1: Data and Hypothesis
plt.figure(figsize=(8,5))
# Training data
plt.scatter(X, Y, color="blue", label="Training Data")

# Hypothesis line
x_vals = np.linspace(X.min(), X.max(), 100).reshape(-1,1)
x_bias_vals = np.c_[np.ones((x_vals.shape[0],1)), x_vals]
y_vals = x_bias_vals.dot(theta)

plt.plot(x_vals, y_vals, color="red", label="Hypothesis (hθ(x))")

plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.title("Linear Regression Fit")
plt.savefig("Linear Regression Fit.png")


#Plot 2:Cost vs Iterations
plt.figure(figsize=(8,5))
plt.plot(range(len(J_history)), J_history, color="green")
plt.xlabel("Iterations")
plt.ylabel("Cost J(θ)")
plt.title("Convergence of Gradient Descent")
plt.savefig("Convergence of Gradient Descent.png")

#3.,4.
contour_plot(theta_history,J_history,X_bias,Y,best["lr"])

#5.
#contour plots for lr: 0.001, 0.025, 0.1 with epsilon: 1e-6
for i in req_indexes:
    lr_val = results[i]["lr"]
    contour_plot(history[i]["theta_hist"],history[i]["J_hist"],X_bias,Y,lr_val)