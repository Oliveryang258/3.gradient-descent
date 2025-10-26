import matplotlib.pyplot as plt

x_data = [1.0,2.0,3.0]
y_data = [2.0,4.0,6.0]

w = 1.0

def forward(x,w):
    return x*w

#因为采用的随机梯度法， 所以不需要像之前那样遍历所有训练集
#所以损失函数和梯度函数只需要写有一个值的情况足以
def loss(x,y,w):
    y_pred = forward(x,w)
    return (y_pred - y) ** 2

def grad(x,y,w):
    #这个即为loss关于w的偏导数式子
    grad = 2*x*(x*w - y)
    return grad
#这里这个是事前打印出对x为4这一组的预测值
print("predict (before training)", 4, forward(4,w))

epoch_list = []
loss_list = []
for epoch in range(100):
    for(x,y) in zip(x_data,y_data):
        l = loss(x,y,w)
        gradient = grad(x,y,w)
        w =  w - 0.01*gradient
        print("grad =",gradient)
    print("epoch = ",epoch,"w =",w,"loss = ",l)
    epoch_list.append(epoch)
    loss_list.append(l)

#是事前打印出通过随机梯度下降算法之后对x为4这一组的预测值
print("predict (after training)",4,forward(4,w))
#画一个2D线图
plt.plot(epoch_list,loss_list)
plt.ylabel('loss')
plt.xlabel('epoch')
plt.show()