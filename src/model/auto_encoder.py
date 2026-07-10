import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, image_size: int):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}")

        self.encoded_size = image_size // 16

        # input: (B, 3, 224, 224)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)
        self.relu1 = nn.ReLU()

        # input: (B, 64, 112, 112)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.relu2 = nn.ReLU()

        # input: (B, 128, 56, 56)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.relu3 = nn.ReLU()

        # input: (B, 256, 28, 28) | output: (B, 256, 14, 14)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)
        self.relu4 = nn.ReLU()

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.relu3(self.conv3(x))
        x = self.relu4(self.conv4(x))
        return x


class BottleNeck(nn.Module):
    def __init__(self, latent_dim: int, _type: str, image_size: int):
        super().__init__()

        self.encoded_size = image_size // 16
        self.type = _type

        if _type == "linear":
            self.flatten = nn.Flatten()
            self.to_latent = nn.Linear(256 * self.encoded_size * self.encoded_size, latent_dim)

        elif _type == "spatial":
            self.to_latent = nn.Conv2d(256, latent_dim, kernel_size=1)

        else:
            raise TypeError("지원하지 않는 BottleNeck 유형입니다.")

    def forward(self, x):
        if self.type == "linear":
            x = self.flatten(x)
    
        return self.to_latent(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, _type: str, image_size: int):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}")

        self.encoded_size = image_size // 16
        self.type = _type

        if _type == "linear":
            self.from_latent = nn.Linear(latent_dim, 256 * self.encoded_size * self.encoded_size)
        elif _type == "spatial":
            self.from_latent = nn.Conv2d(latent_dim, 256, kernel_size=1)
        else:
            raise TypeError("지원하지 않는 BottleNeck 유형입니다.")

        self.conv_transpose1 = nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1)
        self.relu1 = nn.ReLU()

        self.conv_transpose2 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
        self.relu2 = nn.ReLU()

        self.conv_transpose3 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.relu3 = nn.ReLU()

        self.conv_transpose4 = nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.from_latent(x)
        if self.type == "linear":
            batch_size = x.shape[0]
            x = x.view(batch_size, 256, self.encoded_size, self.encoded_size)

        x = self.relu1(self.conv_transpose1(x))
        x = self.relu2(self.conv_transpose2(x))
        x = self.relu3(self.conv_transpose3(x))
        x = self.sigmoid(self.conv_transpose4(x))
        return x


class AutoEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        image_size = int(cfg.transforms.image_size)
        latent_dim = int(cfg.model.latent_dim)

        self.encoder = Encoder(image_size=image_size)
        self.bottle_neck = BottleNeck(latent_dim=latent_dim, image_size=image_size, _type=cfg.bottle_neck.type)
        self.decoder = Decoder(latent_dim=latent_dim, image_size=image_size, _type=cfg.bottle_neck.type)

    def forward(self, x):
        x = self.encoder(x)
        z = self.bottle_neck(x)
        x_hat = self.decoder(z)
        return x_hat, z
