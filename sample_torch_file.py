import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

"""
1. DATA PIPELINE
We must convert images into tensors and normalize them. 
Neural networks converge faster when input data is centered around 0 
with a small range (like -1 to 1).
"""
transform = transforms.Compose([
    transforms.ToTensor(),  # Converts PIL Image (H, W, C) range [0, 255] to Tensor (C, H, W) range[0.0, 1.0]
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Subtracts mean (0.5) and divides by std (0.5)
])

# Downloading the dataset. root is the folder, train=True means we want the training set.
train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)

# The DataLoader manages batching. Instead of loading all 50k images into memory,
# it feeds the model data in small "batches" of 32, which is memory-efficient.
train_loader = torch.utils.data.DataLoader(train_set, batch_size=1, shuffle=True)

"""
2. MODEL ARCHITECTURE
In PyTorch, models are defined as classes inheriting from nn.Module.
The 'nn.Module' base class handles parameter tracking, GPU/CPU movement, 
and weight initialization for you.
"""


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Conv2d parameters: (input_channels, output_channels, kernel_size, padding)
        # 3 channels (RGB) in, 16 feature maps out.
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)

        # MaxPool2d reduces spatial dimensions (32x32 -> 16x16) to focus on key features.
        self.pool = nn.MaxPool2d(2, 2)

        # After convolution and pooling: 16 channels * 16 pixels * 16 pixels = 4096.
        # We map these 4096 features down to 10 output classes.
        self.fc1 = nn.Linear(16 * 16 * 16, 10)

    def forward(self, x):
        """
        The forward method defines the logic.
        It is NOT called directly; we call the model object (e.g., model(x)).
        """
        x = self.pool(torch.relu(self.conv1(x)))  # Apply Conv -> Activation (ReLU) -> Pooling (1,16,16,16)
        x = x.view(-1, 16 * 16 * 16)  # Reshape (flatten) tensor from 3D to 1D (1,4096)
        x = self.fc1(x)  # Pass through the linear layer for classification (1,10)
        return x

model = SimpleCNN()
"""
3. OPTIMIZATION SETUP
'CrossEntropyLoss' is the standard for multi-class classification.
'Adam' is an adaptive optimizer; it adjusts the learning rate for each 
parameter automatically during training.
"""
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

"""
4. THE TRAINING LOOP
This is the heart of the learning process.
"""
model.train()  # Switches on modules like Dropout/BatchNorm

for epoch in range(2):  # Epoch = one full pass through the entire dataset
    running_loss = 0.0

    # enumerate() gives us a counter (i) and the batch data (images, labels)
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data

        """
        Step A: Zero the gradients.
        PyTorch accumulates gradients by default. If we don't zero them,
        the new gradients will be added to the old ones from previous batches,
        breaking the learning process.
        """
        optimizer.zero_grad()

        """
        Step B: Forward pass.
        We pass the images through the model to get predictions.
        """
        outputs = model(inputs)

        """
        Step C: Loss calculation.
        Compare the model's predictions (outputs) to the actual truth (labels).
        """
        loss = criterion(outputs, labels)

        """
        Step D: Backward pass (Backpropagation).
        The 'loss.backward()' command traverses the computation graph 
        backwards to calculate how much each weight contributed to the loss.
        """
        loss.backward()

        """
        Step E: Parameter update.
        'optimizer.step()' takes the calculated gradients and updates
        the model's internal weights (w = w - learning_rate * gradient).
        """
        optimizer.step()

        running_loss += loss.item()

        # Logging to see how training is progressing
        if i % 500 == 499:
            print(f'Epoch {epoch + 1}, Batch {i + 1}, Loss: {running_loss / 500:.3f}')
            running_loss = 0.0

print('Finished Training')


