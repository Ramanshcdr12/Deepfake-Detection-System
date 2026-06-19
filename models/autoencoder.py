import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ConvolutionalAutoencoder(nn.Module):
    """
    U-Net style convolutional autoencoder trained on authentic faces.

    The latent bottleneck forces compression while skip connections preserve
    facial geometry, making reconstruction residuals useful for localization.
    """

    def __init__(self, latent_channels=256):
        super().__init__()
        self.enc1 = ConvBlock(3, 32)
        self.enc2 = ConvBlock(32, 64, stride=2)
        self.enc3 = ConvBlock(64, 128, stride=2)
        self.enc4 = ConvBlock(128, latent_channels, stride=2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(latent_channels, latent_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(latent_channels, latent_channels, kernel_size=1),
        )

        self.dec3 = UpBlock(latent_channels, 128, 128)
        self.dec2 = UpBlock(128, 64, 64)
        self.dec1 = UpBlock(64, 32, 32)
        self.output = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        z = self.enc4(s3)
        return self.bottleneck(z), (s1, s2, s3)

    def forward(self, x):
        z, (s1, s2, s3) = self.encode(x)
        x = self.dec3(z, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        return self.output(x)


class VariationalAutoencoder(nn.Module):
    """Optional compact VAE for experimentation and future comparison."""

    def __init__(self, latent_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3, 32, stride=2),
            ConvBlock(32, 64, stride=2),
            ConvBlock(64, 128, stride=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.mu = nn.Linear(128, latent_dim)
        self.logvar = nn.Linear(128, latent_dim)
        self.project = nn.Linear(latent_dim, 128 * 28 * 28)
        self.decoder = nn.Sequential(
            ConvBlock(128, 128),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(128, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(64, 32),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Sigmoid(),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        features = self.encoder(x)
        mu = self.mu(features)
        logvar = self.logvar(features)
        z = self.reparameterize(mu, logvar)
        decoded = self.project(z).view(-1, 128, 28, 28)
        return self.decoder(decoded), mu, logvar
