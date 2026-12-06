import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import pandas as pd
import time

#training function
def train(X,Y,separate_covariance=False):
    m,d=X.shape
    phi=np.mean(Y,axis=0)
    mu0=np.mean(X[Y.ravel()==0],axis=0)
    mu1=np.mean(X[Y.ravel()==1],axis=0)
    if separate_covariance:
        sigma0=np.zeros((d,d))
        sigma1=np.zeros((d,d))
        for i in range(m):
            xi=X[i]
            mu=mu1 if Y[i]==1 else mu0
            diff=(xi-mu).reshape(-1,1)
            if Y[i]==1:
                sigma1+=diff@diff.T
            else:
                sigma0+=diff@diff.T
        sigma0/=np.sum(Y==0)
        sigma1/=np.sum(Y==1)
        mu1=mu1.reshape(-1,1)
        mu0=mu0.reshape(-1,1)
        return phi,mu0,mu1,sigma0,sigma1
    sigma=np.zeros((d,d))
    for i in range(m):
        xi=X[i]
        mu=mu1 if Y[i]==1 else mu0
        diff=(xi-mu).reshape(-1,1)
        sigma+=diff@diff.T
    sigma/=m
    mu1=mu1.reshape(-1,1)
    mu0=mu0.reshape(-1,1)
    return phi,mu0,mu1,sigma

def decision_boundary_linear(phi,mu0,mu1,sigma):
    sigma_inv=np.linalg.inv(sigma)
    W=sigma_inv@(mu1-mu0)
    b=-0.5*(mu1.T@sigma_inv@mu1-mu0.T@sigma_inv@mu0)+np.log(phi/(1-phi))
    return W,b

def decision_boundary_quadratic(X,phi,mu0,mu1,sigma0,sigma1):
    sigma_inv0=np.linalg.inv(sigma0)
    sigma_inv1=np.linalg.inv(sigma1)
    logdet0 = np.log(np.linalg.det(sigma0))
    logdet1 = np.log(np.linalg.det(sigma1))
    Z= []
    for x in X:
        x = x.reshape(-1, 1)

        # log-likelihood for class 0
        diff0 = x - mu0.reshape(-1, 1)
        logp0 = np.log(1-phi) - 0.5 * (diff0.T @ sigma_inv0 @ diff0) - 0.5 * logdet0

        # log-likelihood for class 1
        diff1 = x - mu1.reshape(-1, 1)
        logp1 = np.log(phi) - 0.5 * (diff1.T @ sigma_inv1 @ diff1) - 0.5 * logdet1

        Z.append(logp1-logp0)

    return np.array(Z).reshape(-1)

#data loading and preprocessing
X=np.loadtxt('Q4_data/q4x.dat')
Y_raw=np.loadtxt('Q4_data/q4y.dat',dtype=str)
#encoding labels
Y=np.where(Y_raw=='Alaska',0,1)
#noramlizing data
X=(X-np.mean(X,axis=0))/np.std(X,axis=0)

#training (same covariance matrix)
phi_a,mu0_a,mu1_a,sigma_a=train(X,Y)
print(f"phi: {phi_a}")
print(f"mu0: {mu0_a.ravel()}")
print(f"mu1: {mu1_a.ravel()}")
print(f"sigma: {sigma_a}")

#training (separate covariance matrices)
phi_b,mu0_b,mu1_b,sigma0_b,sigma1_b=train(X,Y,separate_covariance=True)
print(f"phi: {phi_b}") 
print(f"mu0: {mu0_b.ravel()}")
print(f"mu1: {mu1_b.ravel()}")
print(f"sigma0: {sigma0_b}")
print(f"sigma1: {sigma1_b}")

#plotting decision boundary
plt.figure(figsize=(8,8))

# scatter
plt.scatter(X[Y==0,0], X[Y==0,1], c='red', label="Class 0", alpha=0.6)
plt.scatter(X[Y==1,0], X[Y==1,1], c='blue', label="Class 1", alpha=0.6)

# grid for decision boundaries
x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                        np.linspace(y_min, y_max, 200))
grid = np.c_[xx.ravel(), yy.ravel()]

# linear decision boundary
W, b = decision_boundary_linear(phi_a, mu0_a, mu1_a, sigma_a)
Z_linear = grid @ W + b
Z_linear = Z_linear.reshape(xx.shape)
CS1 = plt.contour(xx, yy, Z_linear, levels=[0], colors='green', linewidths=2, linestyles='--')
plt.scatter([], [], color='green', linestyle='--', label='LDA boundary')

# quadratic decision boundary
Z_quadratic = decision_boundary_quadratic(grid, phi_b, mu0_b, mu1_b, sigma0_b, sigma1_b)
Z_quadratic = Z_quadratic.reshape(xx.shape)
CS2 = plt.contour(xx, yy, Z_quadratic, levels=[0], colors='purple', linewidths=2, linestyles='-')
plt.scatter([], [], color='purple', label='QDA boundary')

#gaussian contours
def gaussian_pdf(X, mu, sigma):
    mu = mu.ravel()
    d = mu.shape[0]
    det = np.linalg.det(sigma)
    inv = np.linalg.inv(sigma)
    norm_const = 1.0 / (np.power((2 * np.pi), d/2) * np.sqrt(det))
    diff = X - mu
    return norm_const * np.exp(-0.5 * np.sum(diff @ inv * diff, axis=1))


for mu, sigma, color in [(mu0_b, sigma0_b, 'red'), (mu1_b, sigma1_b, 'blue')]:
    grid = np.c_[xx.ravel(), yy.ravel()] 
    Z = gaussian_pdf(grid, mu, sigma)   
    Z = Z.reshape(xx.shape)
    plt.contour(xx, yy, Z, levels=5, colors=color, alpha=0.7)

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("LDA vs QDA Decision Boundaries with Gaussian Contours")
plt.legend()
plt.grid(alpha=0.3)
plt.axis("equal")
plt.savefig("LDA vs QDA Decision Boundaries with Gaussian Contours.png")


