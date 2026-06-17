import numpy as np

class LinearReg():
    def __init__(self):
        self.coef_ = []
        self.intercept_ = 0
    def fit(self, X, y, z = None, method=0, iterations=1000000, announce = 10000, LR=0.01):
        N, d = X.shape
        A = np.ones((N,d+1), float)
        A[:,:-1] = X[:]
        At = A.transpose()
        if(method==0): # Analytical Solution
            w = np.dot(np.dot(np.linalg.inv(np.dot(At,A)),At),y)
            self.coef_ = w[:-1]
            self.intercept_ = w[-1]
        elif(method==1): # Numerical Solution
            w = [0]*(d+1)
            ###
            if z is not None:
                z1 = z[:,:-1]
                z2 = z[:,-1]
            ###
            for it in range(iterations+1):
                error = np.dot(A,w)-y
                loss = np.linalg.norm(error)
                mse = np.mean(error**2)
                if(it%announce==announce-1):
                    print(it, loss, w)
                    print("MSE",mse)
                    ###
                    if it!=0 and z is not None:
                        n_, d_ = z1.shape
                        A_v = np.ones((n_, d_ + 1), float)
                        A_v[:, :-1] = z1[:]
                        vpred = np.dot(A_v,w)
                        # visual = z2.sum()/vpred.sum()
                        loss_v = np.linalg.norm(z2-vpred)
                        mse_v = np.mean((vpred-z2)**2)
                        print("Validation Loss",loss_v,"MSE",mse_v)
                    ###
                gradient = np.dot(At,np.dot(A,w)-y)
                G = gradient/np.linalg.norm(gradient)  # G:單位向量
                w = w - LR*G
            self.coef_ = w[:-1]
            self.intercept_ = w[-1]
        else:
            print('Not in the options.')
    def predict(self, x):
        n,d = x.shape
        A = np.ones((n,d+1), float)
        A[:,:-1] = x[:]
        w = np.array([*self.coef_,self.intercept_])
        return np.dot(A,w,)


if __name__ == "__main__":
    csv_f = '../house_prices_dataset.csv'
    data = np.loadtxt(csv_f, delimiter=',', skiprows=1)
    train_d = data[:7000]
    valid_d = data[7000:8500]
    test_d = data[8500:10000]
    print("Dataset Well Prepared")

    x = train_d[:, :-1]  # take every row's column except last
    y = train_d[:, -1]  # take every row's last column
    z = valid_d[:]

    model_mm = LinearReg()
    model_mm.fit(x, y, z, 1, iterations=5000000, LR=0.0001, preprocess='z1-score')

    pred = model_mm.predict(x)
    loss = np.linalg.norm(y - pred)
    print("model.coef_:", model_mm.coef_)
    print("model_intercept:", model_mm.intercept_)
    print("loss:", loss)

    x_ = test_d[:, :-1]
    y_ = test_d[:, -1]
    pred_ = model_mm.predict(x_)
    loss_ = np.linalg.norm((y_ - pred_))
    print("test loss:", loss_)








