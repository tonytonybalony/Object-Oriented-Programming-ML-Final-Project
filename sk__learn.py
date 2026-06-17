import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from My_Learn.linear_model import LinearReg


csv_file = './ML_datasets/regression/F2C_train.csv'
train_data = np.loadtxt(csv_file, delimiter=',')
print('train:', train_data.shape)

csv_file = './ML_datasets/regression/F2C_test.csv'
test_data = np.loadtxt(csv_file, delimiter=',')
print('test:', test_data.shape)



F_seq = train_data[:,0]
C_seq = train_data[:,1]
C_std = (F_seq-32)*5/9   # 理論值

plt.plot(F_seq, C_seq, 'bo')
plt.plot(F_seq, C_std,'r*')
plt.legend(['observations','theoretical values'])
plt.xlabel('Degree F')
plt.ylabel('Degree C')
plt.show()



X = train_data[:,:-1]
y = train_data[:,-1]

model = LinearReg()
model.fit(X, y)

X_ = test_data[:,:-1]
y_ = test_data[:,-1]
pred = model.predict(X_)
loss = np.linalg.norm(y_-pred)
print(model.coef_, model.intercept_, loss)