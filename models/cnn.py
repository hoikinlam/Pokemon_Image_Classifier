import torch
import torch.nn as nn


# Residual block with two convolutions and a skip connection
class ResidualBlock(nn.Module):
    def __init__(self, channels: int, use_batchnorm: bool):
        super().__init__()

        # First convolution in the residual block
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        # Batch normalization after first convolution
        self.bn1 = nn.BatchNorm2d(channels) if use_batchnorm else nn.Identity()

        # Second convolution in the residual block
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        # Batch normalization after second convolution
        self.bn2 = nn.BatchNorm2d(channels) if use_batchnorm else nn.Identity()

        # ReLU activation used inside the block
        self.relu = nn.ReLU()

    def forward(self, x):
        # Save input for the skip connection
        identity = x

        # Apply first conv + BN + ReLU
        out = self.relu(self.bn1(self.conv1(x)))

        # Apply second conv + BN
        out = self.bn2(self.conv2(out))

        # Add skip connection and apply final ReLU
        out = self.relu(out + identity)

        return out


class CNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        use_batchnorm: bool = False,
        dropout: float = 0.0
    ):
        super().__init__()

        layers = []

        # Conv -> BN -> ReLU -> MaxPool block
        def add_conv(in_ch: int, out_ch: int, do_pool: bool):
            # Convolution layer
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))

            # Batch normalization for stability
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))

            # Nonlinearity
            layers.append(nn.ReLU())

            # Optional spatial downsampling
            if do_pool:
                layers.append(nn.MaxPool2d(2))

        # First convolutional block
        add_conv(3, 32, do_pool=True)

        # Second convolutional block
        add_conv(32, 64, do_pool=True)

        # Third convolutional block
        add_conv(64, 128, do_pool=False)

        # Residual block to improve gradient flow and model capacity
        layers.append(ResidualBlock(128, use_batchnorm=use_batchnorm))

        # Fourth convolutional block with downsampling
        add_conv(128, 128, do_pool=True)

        # Adaptive pooling to make model robust to different image sizes
        layers.append(nn.AdaptiveAvgPool2d((4, 4)))

        # Combine all convolutional layers into a single module
        self.features = nn.Sequential(*layers)

        # List to build the classifier head
        classifier_layers = []

        # Flatten spatial features into a vector
        classifier_layers.append(nn.Flatten())

        # Fully connected layer for feature mixing
        classifier_layers.append(nn.Linear(128 * 4 * 4, 256))

        # Nonlinearity for classifier
        classifier_layers.append(nn.ReLU())

        # Optional dropout to reduce overfitting
        if dropout > 0.0:
            classifier_layers.append(nn.Dropout(p=dropout))

        # Final linear layer producing class logits
        classifier_layers.append(nn.Linear(256, num_classes))

        # Combine classifier layers into a single module
        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x):
        # Extract convolutional features
        x = self.features(x)

        # Produce class logits
        x = self.classifier(x)

        return x
