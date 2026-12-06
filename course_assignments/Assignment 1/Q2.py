import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

def cost(Xb, theta, Y):
    m = Xb.shape[0]
    h = Xb.dot(theta)
    return (1/(2*m)) * np.sum(np.square(Y - h))

def theta_hist_to_3d(theta_hist):
    T, D = theta_hist.shape
    if D >= 3:
        return theta_hist[:, :3]
    out = np.zeros((T, 3))
    out[:, :D] = theta_hist
    return out

def SGD(Xb, Y, lr, epsilon, batch_size, max_epochs=100):
    # initialize theta
    theta = np.zeros((Xb.shape[1],1))
    m = Xb.shape[0]

    # initialize history
    cost_hist = []
    theta_history = []
    prev_cost = float('inf')

    for epoch in range(max_epochs):
        # shuffle data each epoch
        perm = np.random.permutation(m)
        Xb = Xb[perm]
        Y = Y[perm]

        k = m // batch_size
        epoch_cost = 0

        for i in range(0, m, batch_size):
            X_batch = Xb[i:i+batch_size]
            Y_batch = Y[i:i+batch_size]

            h = X_batch.dot(theta)
            grad = (1/X_batch.shape[0]) * X_batch.T.dot(h - Y_batch)
            theta = theta - lr * grad

            # accumulate batch cost into epoch cost
            epoch_cost += (1/k) * cost(X_batch, theta, Y_batch)
            theta_history.append(theta.ravel().copy())

        # record at epoch level
        cost_hist.append(epoch_cost)

        # convergence check
        if abs(epoch_cost - prev_cost) <= epsilon:
            return theta, np.array(cost_hist), np.array(theta_history)

        prev_cost = epoch_cost

    return theta, np.array(cost_hist), np.array(theta_history)


#1.
# Data generation
n=1000000
x1=np.random.normal(3,4,size=n)
x2=np.random.normal(-1,4,size=n)
X=np.column_stack((x1,x2))#shape: (n,2)

theta_org=np.array([3,1,2]).reshape(-1,1)#shape: (3,1)
bias=np.ones((n,1))
X_bias=np.hstack((bias,X))#shape: (n,3)
Y=X_bias.dot(theta_org)+np.random.normal(0,np.sqrt(2),size=(n,1))#shape: (n,1)

#splitting data
split_idx = int(0.8 * len(X))
X_train, X_test = X_bias[:split_idx], X_bias[split_idx:]
Y_train, Y_test = Y[:split_idx], Y[split_idx:]

#2.
#training the model
learning_rate=0.001
epsilon=1e-6
batch_sizes=[1,80,8000,80000] #remove 1 for faster convergence
runs=[]
for batch_size in batch_sizes:
    start=time.time()
    theta, J_history, theta_history = SGD(X_train, Y_train, learning_rate, epsilon, batch_size)
    end=time.time()
    time_taken=end-start
    runs.append({
        "batch size": batch_size,
        "theta": theta,
        "J_hist": J_history,
        "theta_hist": theta_history,
        "time": time_taken
    })
    print(f"Batch size: {batch_size}")
    print(f"Learned parameters: {theta.ravel()}")
    print(f"Training time: {time_taken:.4f} seconds\n")
    test_cost = cost(X_test, theta, Y_test)
#4.
    print(f"MSE on train data : {J_history[-1]}")
    print(f"MSE on test data : {test_cost}\n")

#3.
#closed form solution
start=time.time()
theta_closed_form = np.linalg.inv(X_train.T.dot(X_train)).dot(X_train.T).dot(Y_train)
end=time.time()
time_taken=end-start
print(f"Closed form solution parameters: {theta_closed_form.ravel()}")
print(f"Closed form solution training time: {time_taken:.4f} seconds")
test_cost_closed_form = cost(X_test, theta_closed_form, Y_test)
train_cost_closed_form = cost(X_train, theta_closed_form, Y_train)
#4.
print(f"MSE on train data (closed form): {train_cost_closed_form}")
print(f"MSE on test data (closed form): {test_cost_closed_form}\n")

#5.
#plotting theta history for batch sizes
fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

for idx, run in enumerate(runs):
    th3 = theta_hist_to_3d(np.asarray(run["theta_hist"]))  # (T, 3)
    max_points = 5000
    if th3.shape[0] > max_points:
        idxs = np.linspace(0, th3.shape[0]-1, max_points, dtype=int)
        th3 = th3[idxs]
    c = colors[idx % len(colors)]
    # full trajectory
    ax.plot(th3[:,0], th3[:,1], th3[:,2], '-', lw=2, color=c,
            label=f"batch={run['batch size']} (t={run['time']:.2f}s)")
    # start and end markers
    ax.scatter(th3[0,0],  th3[0,1],  th3[0,2],  marker='o', s=50, color=c, alpha=0.8)
    ax.scatter(th3[-1,0], th3[-1,1], th3[-1,2], marker='^', s=70, color=c, alpha=0.95)

ax.set_xlabel(r'$\theta_0$')
ax.set_ylabel(r'$\theta_1$')
ax.set_zlabel(r'$\theta_2$')
ax.set_title('Parameter Trajectories in 3D for Varying Batch Sizes')
ax.legend()
plt.tight_layout()
plt.savefig("SGD Parameter Trajectories for Varying Batch Sizes.png")
