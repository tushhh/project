import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ChannelAttention(nn.Module):
    """CBAM channel attention (Woo et al., ECCV 2018)."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c = x.shape[:2]
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx  = self.fc(self.max_pool(x).view(b, c))
        return x * self.sigmoid(avg + mx).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """CBAM spatial attention."""
    def __init__(self):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.amax(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


class ResBlock(nn.Module):
    """Conv-BN-ReLU + optional MaxPool + CBAM + residual skip."""
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True))
        self.down = nn.MaxPool2d(2) if pool else nn.Identity()
        self.cbam = CBAM(out_ch)
        skip = [nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)]
        if pool:
            skip.insert(0, nn.AvgPool2d(2, 2))
        self.skip = nn.Sequential(*skip)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.cbam(self.down(self.main(x))) + self.skip(x))


class SimpleCNN(nn.Module):
    """4-block CNN with CBAM and residual skip connections, trained from scratch."""
    def __init__(self, num_classes):
        super().__init__()
        self.block1 = ResBlock(3,   32,  pool=True)
        self.block2 = ResBlock(32,  64,  pool=True)
        self.block3 = ResBlock(64,  128, pool=True)
        self.block4 = ResBlock(128, 256, pool=False)
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.35), nn.Linear(256, 128),
            nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(128, num_classes))

    def forward(self, x):
        for blk in [self.block1, self.block2, self.block3, self.block4]:
            x = blk(x)
        return self.classifier(self.pool(x))


class DenseNet121MultiScale(nn.Module):
    """DenseNet121 with 3-level multi-scale feature fusion (256+512+1024 = 1792 ch)."""
    def __init__(self, backbone, num_classes):
        super().__init__()
        f = backbone.features
        self.stage1 = nn.Sequential(
            f.conv0, f.norm0, f.relu0, f.pool0,
            f.denseblock1, f.transition1,
            f.denseblock2, f.transition2)
        self.stage2 = nn.Sequential(f.denseblock3, f.transition3)
        self.stage3 = nn.Sequential(f.denseblock4, f.norm5)
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(1792, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, num_classes))

    def forward(self, x):
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = F.relu(self.stage3(s2), inplace=True)
        return self.classifier(torch.cat([
            self.pool(s1).flatten(1),
            self.pool(s2).flatten(1),
            self.pool(s3).flatten(1)], dim=1))


def create_model(model_name, num_classes, pretrained=True):
    name = model_name.lower()
    if name == 'simple_cnn':
        return SimpleCNN(num_classes)
    if name == 'resnet18':
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == 'mobilenet_v3_small':
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if name == 'efficientnet_b0':
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if name == 'densenet121':
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        return DenseNet121MultiScale(models.densenet121(weights=w), num_classes)
    raise ValueError(f'Unknown model: {model_name}')
