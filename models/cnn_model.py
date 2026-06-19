import timm
import torch
import torch.nn as nn


class DeepfakeClassifier(nn.Module):
    def __init__(
        self,
        model_name="efficientnet_b4",
        pretrained=True,
        num_classes=1,
        hidden_dim=256,
        dropout_head=0.35,
        dropout_mid=0.25,
    ):
        super().__init__()

        self.encoder = timm.create_model(model_name, pretrained=pretrained)
        self.freeze_backbone()

        in_features = self.encoder.get_classifier().in_features
        self.encoder.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(dropout_head),
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout_mid),
            nn.Linear(hidden_dim, num_classes),
        )

        for param in self.encoder.classifier.parameters():
            param.requires_grad = True

    def freeze_backbone(self):
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.encoder.classifier.parameters():
            param.requires_grad = True

    def unfreeze_last_n_blocks(self, n_blocks=2):
        for param in self.encoder.classifier.parameters():
            param.requires_grad = True

        if hasattr(self.encoder, "conv_head"):
            for param in self.encoder.conv_head.parameters():
                param.requires_grad = True
        if hasattr(self.encoder, "bn2"):
            for param in self.encoder.bn2.parameters():
                param.requires_grad = True
        if hasattr(self.encoder, "blocks"):
            for block in list(self.encoder.blocks)[-n_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True

    def unfreeze_all(self):
        for param in self.encoder.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.encoder(x)

    def forward_video(self, x):
        batch_size, frames, channels, height, width = x.size()
        x = x.view(batch_size * frames, channels, height, width)
        logits = self.encoder(x)
        logits = logits.view(batch_size, frames, -1)
        return torch.mean(logits, dim=1)


if __name__ == "__main__":
    model = DeepfakeClassifier(model_name="efficientnet_b4", pretrained=False)
    dummy_image = torch.randn(2, 3, 224, 224)
    print("Image output shape:", model(dummy_image).shape)
    dummy_video = torch.randn(2, 10, 3, 224, 224)
    print("Video output shape:", model.forward_video(dummy_video).shape)
