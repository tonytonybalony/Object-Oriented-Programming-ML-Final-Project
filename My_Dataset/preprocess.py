import numpy as np

class Dataset:
    def __init__(self,dat_f,rdp = True,splt = [0.7,0.15,0.15]):
        data = np.loadtxt(dat_f,dtype=np.float32,skiprows=1)
        datas = np.random.permutation(data) if rdp else data
        self.data = datas
        self.shape = datas.shape
        self.spt = [i/(sum(splt))  for i in splt]
        self.train = datas
        self.valid = datas
        self.test = datas

        print('total data:',self.shape)
        print('train:', self.train.shape)
        print('valid:', self.valid.shape)
        print('test:', self.test.shape)
        self.__dataname__(dat_f)
    @classmethod
    def __dataname__(cls, dn):
        cls.__name__ = dn[2:-4].replace('_',' ').upper()
        print(f"Using Dataset: {cls.__name__}")
    @property
    def train(self):
        return self.__train
    @train.setter
    def train(self,x):
        self.__train = x[ : round(self.spt[0]*self.data.shape[0])]
    @property
    def valid(self):
        return self.__valid
    @valid.setter
    def valid(self,x):
        self.__valid = x[round(self.spt[0]*self.data.shape[0]):round((self.spt[0]+self.spt[1])*self.data.shape[0])]
    @property
    def test(self):
        return self.__test
    @test.setter
    def test(self,x):
        self.__test = x[round((self.spt[0] + self.spt[1]) * self.data.shape[0]):]





def preproc_dl_train(tt):
    x = tt[:,:]
    x_mean = []
    x_std = []
    for i in range(x.shape[-1]-1):
        i_mean = x[:,i].mean()
        i_std = x[:,i].std()
        if i_std==0:i_std=1
        x_mean.append(i_mean)
        x_std.append(i_std)
        x[:,i] = (x[:,i]-i_mean)/i_std
    x_mean = np.array(x_mean)
    x_std = np.array(x_std)
    return x, x_mean, x_std

def preproc_dl_inf(x,mn,std):
    for i in range(len(x[0])):
        x[:,i] = (x[:,i]-mn[i])/std[i]
    return x

if __name__ == "__main__":
    a = Dataset('../airfoil_self_noise.dat',rdp =True,splt = [0.7,0.15,0.15])
    print(a.train[0])






