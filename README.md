# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.

## Problem Statement and Dataset
<img width="820" height="406" alt="image" src="https://github.com/user-attachments/assets/c3aa46d7-d019-4ee2-b3e2-546a59f00acd" />

## Problem Statement:

Images often contain "noise" (random graininess or static) due to poor lighting or camera limitations, which can hide important details. The goal is to build a Convolutional Autoencoder that takes a noisy version of an MNIST digit as input and reconstructs a clean, denoised version of that same digit.

## Theory

1.What is an Autoencoder? An Autoencoder is a type of neural network that learns to compress data into a short "summary" and then reconstructs the original data from that summary. It consists of two main parts:

Encoder: Compresses the input image into a lower-dimensional representation (latent space). Decoder: Takes that compressed representation and expands it back into a full-sized image.

2.Convolutional Layers: Instead of using standard flat layers, we use Convolutional layers because they are much better at recognizing spatial patterns in images (like edges and curves).

Encoder: Uses Conv2d layers to reduce the height and width of the image while increasing the number of filters. Decoder: Uses ConvTranspose2d (often called Deconvolution) to "upsample" or grow the image back to its original 
28
×
28
 size.

3.Image Denoising In a Denoising Autoencoder, we intentionally corrupt the input images by adding Gaussian Noise. The model is then forced to learn the underlying shapes of the digits so it can "ignore" the noise and output only the clean pixels.

## DESIGN STEPS
## Step 1:
Load Dataset
Import required libraries.
Load MNIST handwritten digit dataset.
Convert images into tensor format.
## Step 2:
Add Noise to Images
Add random Gaussian noise to input images.
Clip pixel values between 0 and 1.
## Step 3: 
Create DataLoader
Divide dataset into training and testing sets.
Use DataLoader to create batches for training.
## Step 4: 
Build Autoencoder Model
Design encoder using convolution layers to compress image features.
Design decoder using transpose convolution layers to reconstruct images.
## Step 5: 
Train the Model
Pass noisy images as input and original images as target.
Compute reconstruction loss using Mean Squared Error.
Update model weights using Adam optimizer.
## Step 6: 
Test and Visualize Output
Feed noisy test images to trained model.
Generate denoised images.
Compare original, noisy and reconstructed images visually.



## PROGRAM

### Name: AHAMADH SULAIMAN M

### Register Number: 212224230009

```
# Autoencoder for Image Denoising using PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToTensor()
])

# Load MNIST dataset
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Add noise to images
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)

# Define Autoencoder
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [1,28,28] -> [32,14,14]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # [32,14,14] -> [64,7,7]
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # [64,7,7] -> [32,14,14]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # [32,14,14] -> [1,28,28]
            nn.Sigmoid()  # Output between 0 and 1
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# Initialize model, loss function and optimizer
model = DenoisingAutoencoder().to(device)
criterion = nn.MSELoss()               # Mean Squared Error for reconstruction
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Print model summary
print("Name: AHAMADH SULAIMAN M\nReg no: 212224230009")
summary(model, input_size=(1, 28, 28))

# Train the autoencoder
def train(model, loader, criterion, optimizer, epochs=5):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)

            optimizer.zero_grad()
            outputs = model(noisy_images)
            loss = criterion(outputs, images)   # Compare denoised output vs original clean image
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

# Evaluate and visualize
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print("Name: AHAMADH SULAIMAN M                   ")
    print("Register Number: 212224230009                 ")
    plt.figure(figsize=(18, 6))
    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noisy
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

# Run training and visualization
train(model, train_loader, criterion, optimizer, epochs=5)
visualize_denoising(model, test_loader)


```

### OUTPUT

### Model Summary
<img width="602" height="478" alt="image" src="https://github.com/user-attachments/assets/265eb09d-ad97-4973-81ae-cb678ad47ae0" />


### Training loss

<img width="290" height="165" alt="image" src="https://github.com/user-attachments/assets/68b0a87f-2da5-420d-9fe7-af11f75892d8" />


## Original vs Noisy Vs Reconstructed Image
<img width="1046" height="365" alt="image" src="https://github.com/user-attachments/assets/3c437ae0-9d76-4e13-a447-2942b308e122" />


## RESULT
The autoencoder model was successfully trained to remove noise from images and reconstruct clear handwritten digit images.
