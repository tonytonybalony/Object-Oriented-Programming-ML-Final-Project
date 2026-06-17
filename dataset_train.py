import torch
import torch.nn.modules as nn
import torch.optim as optim
import numpy as np
import dataset_preprocess

csv_f = './airfoil_self_noise.dat'
data = np.loadtxt(csv_f, dtype=np.float32, skiprows=1)
data = dataset_preprocess.preprocess(data)
a, _ = data.shape
b = a
a *= 0.15
a = int(a)
b -= 2*a
print('total data:',data.shape)
train_d = data[:b]
valid_d = data[b:b+a]
test_d = data[b+a:b+2*a]
print('train:',train_d.shape)
print('valid:',valid_d.shape)
print('test:',test_d.shape)

class mymodel(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(5,15),
            nn.ReLU(),
            nn.Linear(15,15),
            nn.ReLU(),
            nn.Linear(15,1)
        )
    def forward(self,x):
        return self.sequential(x)

train_loader = torch.utils.data.DataLoader(train_d, batch_size = 5)
model = mymodel()

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr = 0.01)

model.train()

for epoch in range(2000):
    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        x, y = data[:,:-1].float(), data[:,-1].float().view(-1,1)
        optimizer.zero_grad()
        z = model(x)
        loss = criterion(z,y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if i%100 == 99:
            print(f'Epoch: {epoch+1}, Batch: {i+1}, Loss:{running_loss/500:.3f}')
            running_loss = 0.0
print('Finished Training')