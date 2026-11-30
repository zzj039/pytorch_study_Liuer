import torch
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim

batch_size = 64
'''
原始 MNIST 图片是 PIL 图像（像素值 0~255 的整数，H×W 排列）。
ToTensor() 把它转成float类型，同时把范围压缩至[0, 1]，以及把维度由28×28转换为1×28×28
Normalize((0.1307,), (0.3081,)) 做标准化；这两个数字是整个 MNIST 训练集算出来的均值和标准差，
核心是让输入分布"以 0 为中心、尺度为 1"：各维度量级一致，损失函数的等高线更接近圆形，梯度下降不容易走锯齿、收敛更快；
同时配合 ReLU 这类激活，正负均衡，不容易一上来就全落在同一侧导致梯度消失
另外注意 (0.1307,) 是元组，逗号不能省，因为有 C 个通道就要给 C 个均值（RGB 图就写三个），这里灰度图只有 1 个通道
'''
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307, ), (0.3081, ))])

train_dataset = datasets.MNIST(root = 'dataset/mnist', train = True, download = True, transform = transform)
train_loader = DataLoader(train_dataset, shuffle = True, batch_size = batch_size)

test_dataset = datasets.MNIST(root = 'dataset/mnist', train = False, download = True, transform = transform)
test_loader = DataLoader(test_dataset, shuffle = False, batch_size = batch_size)

class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 10, kernel_size = 5) # 第一层卷积，输入1通道，输出10通道，卷积核为5×5
        self.conv2 = torch.nn.Conv2d(10, 20, kernel_size = 5)
        self.pooling = torch.nn.MaxPool2d(2)
        self.full_connected = torch.nn.Linear(320, 10)

    def forward(self, x):
        bs = x.size(0) # 取当前这批数据的真实样本数。PyTorch 的 Tensor 形状是 [N, C, H, W]
        x = F.relu(self.pooling(self.conv1(x)))
        x = F.relu(self.pooling(self.conv2(x)))
        x = x.view(bs, -1)
        # 把 4 维张量 [bs, 20, 4, 4] 压成 2 维 [bs, 320]，因为 Linear 只允许 2 维输入
        # bs：第一维保持 batch 不变
        # -1："剩下的一个维度自动算"，PyTorch 会自动推成 20 * 4 * 4 = 320
        x = self.full_connected(x)
        return x

model = Net()
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model.to(device) # Convert parameters and buffers of all modules to CUDA Tensor.

# 衡量模型预测的概率分布和真实答案差多远。
# 真实答案是 one-hot（比如第 3 类是 1，其余全 0），所以公式简化成只看"正确类别那个位置预测了多少概率"
criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr = 0.01, momentum = 0.5)
# 原始SGD只看当前这一步的梯度，加入动量后，会带有历史速度

def train(epoch):
    running_loss = 0.0

    for batch_idx, data in enumerate(train_loader, 0): # enumerate(..., 0) 给每次迭代加一个计数器，0 表示从 0 开始编号
        inputs, target = data
        inputs, target = inputs.to(device), target.to(device) # Send the inputs and targets at every step to the GPU
        optimizer.zero_grad()# forward + backward + update

        outputs = model(inputs)
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if batch_idx % 300 == 299:
            print('[%d, %5d] loss: %.3f' % (epoch + 1, batch_idx + 1, running_loss / 300))
            running_loss = 0.0

def test():
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device) # Send the inputs and targets at every step to the GPU
            outputs = model(images)
            _, predicted = torch.max(outputs, dim=1)
            # outputs 形状是 [64, 10]：64 张图，每张 10 个类别分数。torch.max 沿 dim=1（在 10 个类别里比）找最大值
            # 只关心"预测的是哪个数字"，最大值本身没用，所以用 _ 这个惯用变量名把它丢掉
            total += labels.size(0)
            # labels 形状是 [64]，size(0) 就是 batch 里的样本数，也就是累计看了多少张
            correct += (predicted == labels).sum().item() # 注意有item(),否则是张量，还要有计算图
    print('Accuracy on test set: %d %%' % (100 * correct / total))

if __name__ == '__main__':
    for epoch in range(10):
        train(epoch)
        test()
