import os  # File path operations for pretrained weight caching
import pickle  # Custom unpickler to safely extract official YOLOv7-tiny tensors
import types  # Lightweight namespace for pickle_module wrapper
import torch  # Core PyTorch library for tensors and deep learning
import torch.nn as nn  # Neural network layers and building blocks

# Official WongKinYiu YOLOv7-tiny COCO-pretrained release checkpoint
YOLOV7_TINY_URL = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt"


class ConvBlock(nn.Module):
    """
    Standard YOLOv7-tiny convolutional block: Conv2d -> BatchNorm2d -> LeakyReLU(0.1).
    Matches WongKinYiu/yolov7 `models.common.Conv` (eps=1e-3, momentum=0.03).
    """
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ELANTinyBlock(nn.Module):
    """
    YOLOv7-tiny E-ELAN micro-block (layers 2-7, 9-14, 16-21, 23-28 of yolov7-tiny.yaml).
    Splits features into two parallel 1x1 branches, stacks two 3x3 convs on the second branch,
    concatenates all 4 intermediate feature maps in exact YOLOv7 order, and fuses via 1x1 conv.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1, stride=1)
        self.cv2 = ConvBlock(in_channels, hidden_channels, kernel_size=1, stride=1)
        self.cv3 = ConvBlock(hidden_channels, hidden_channels, kernel_size=3, stride=1)
        self.cv4 = ConvBlock(hidden_channels, hidden_channels, kernel_size=3, stride=1)
        self.cv5 = ConvBlock(hidden_channels * 4, out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        y1 = self.cv1(x)
        y2 = self.cv2(x)
        y3 = self.cv3(y2)
        y4 = self.cv4(y3)
        # Matches official yolov7-tiny.yaml Concat from [-1, -2, -3, -4]
        out = torch.cat([y4, y3, y2, y1], dim=1)
        return self.cv5(out)


class SPPCSPCTiny(nn.Module):
    """
    YOLOv7-tiny Spatial Pyramid Pooling block (layers 29-37 of yolov7-tiny.yaml).
    Aggregates multi-scale spatial context (5x5, 9x9, 13x13 max pools) so small
    wildfire/thermal hotspots in high-resolution aerial frames remain prominent.
    """
    def __init__(self, in_channels=512, hidden_channels=256, out_channels=256):
        super().__init__()
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1, stride=1)
        self.cv2 = ConvBlock(in_channels, hidden_channels, kernel_size=1, stride=1)
        self.m1 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.m2 = nn.MaxPool2d(kernel_size=9, stride=1, padding=4)
        self.m3 = nn.MaxPool2d(kernel_size=13, stride=1, padding=6)
        self.cv3 = ConvBlock(hidden_channels * 4, hidden_channels, kernel_size=1, stride=1)
        self.cv4 = ConvBlock(hidden_channels * 2, out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        x1 = self.cv1(x)
        x2 = self.cv2(x)
        p1 = self.m1(x2)
        p2 = self.m2(x2)
        p3 = self.m3(x2)
        # Matches official yolov7-tiny.yaml Concat from [-1, -2, -3, -4]
        y1 = self.cv3(torch.cat([p3, p2, p1, x2], dim=1))
        # Matches official yolov7-tiny.yaml Concat from [-1, -7]
        return self.cv4(torch.cat([y1, x1], dim=1))


def _load_official_yolov7_tiny_layers():
    """
    Downloads (if not cached) and extracts the sequential layer list from official
    WongKinYiu yolov7-tiny.pt without requiring the external yolov7 repo to be installed.
    """
    cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(cache_dir, exist_ok=True)
    ckpt_path = os.path.join(cache_dir, "yolov7-tiny.pt")

    if not os.path.exists(ckpt_path):
        print(f"Downloading pretrained YOLOv7-tiny weights to {ckpt_path}...")
        torch.hub.download_url_to_file(YOLOV7_TINY_URL, ckpt_path, progress=True)

    # Stub out custom wrapper classes from WongKinYiu's `models.*` package;
    # all inner Conv2d, BatchNorm2d, and Tensor objects are standard PyTorch types.
    class _ModelStub:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            self.__dict__.update(state)

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "models" or module.startswith("models."):
                return _ModelStub
            return super().find_class(module, name)

    pickle_proxy = types.SimpleNamespace(
        __name__="pickle",
        Unpickler=_SafeUnpickler,
        load=lambda f, **kw: _SafeUnpickler(f).load(),
        UnpicklingError=pickle.UnpicklingError,
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=pickle_proxy)
    return ckpt["model"]._modules["model"]


def _copy_conv_bn(dst_block: ConvBlock, src_layer, expand_input_to_4ch: bool = False):
    """Copies pretrained Conv2d + BatchNorm2d weights (FP16 -> FP32) into a ConvBlock."""
    src_conv = src_layer._modules["conv"]
    src_bn = src_layer._modules["bn"]

    with torch.no_grad():
        src_w = src_conv.weight.float()
        if expand_input_to_4ch:
            # Copy pretrained RGB filter weights into channels 0, 1, 2
            dst_block.conv.weight[:, :3, :, :].copy_(src_w)
            # Initialize the 4th channel (Thermal) using the mean of the RGB weights
            dst_block.conv.weight[:, 3:4, :, :].copy_(src_w.mean(dim=1, keepdim=True))
        else:
            dst_block.conv.weight.copy_(src_w)

        dst_block.bn.weight.copy_(src_bn.weight.float())
        dst_block.bn.bias.copy_(src_bn.bias.float())
        dst_block.bn.running_mean.copy_(src_bn.running_mean.float())
        dst_block.bn.running_var.copy_(src_bn.running_var.float())
        if hasattr(src_bn, "num_batches_tracked") and src_bn.num_batches_tracked is not None:
            dst_block.bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


class EarlyFusionYOLOv7Tiny(nn.Module):
    """
    Modified YOLOv7-tiny backbone + SPPCSPC-tiny for early fusion of 4-channel inputs
    (RGB + Radiometric Thermal).
    Designed for low-power edge deployment (e.g., drones: ~3.12M params vs ~11.19M for ResNet-18).
    Outputs binary logits (Fire vs. No Fire).
    """
    def __init__(self, pretrained=True, dropout=0.2):
        super(EarlyFusionYOLOv7Tiny, self).__init__()

        # --- Stem (layers 0-1): 4-channel Early Fusion [R, G, B, Thermal] ---
        self.stem0 = ConvBlock(4, 32, kernel_size=3, stride=2)    # Layer 0: P1/2 (256x320)
        self.stem1 = ConvBlock(32, 64, kernel_size=3, stride=2)   # Layer 1: P2/4 (128x160)

        # --- ELAN-tiny Backbone Stages (layers 2-28) ---
        self.stage1 = ELANTinyBlock(64, 32, 64)                   # Layers 2-7:   P2/4  (128x160)
        self.mp1 = nn.MaxPool2d(kernel_size=2, stride=2)          # Layer 8:      P3/8  (64x80)
        self.stage2 = ELANTinyBlock(64, 64, 128)                  # Layers 9-14:  P3/8  (64x80)
        self.mp2 = nn.MaxPool2d(kernel_size=2, stride=2)          # Layer 15:     P4/16 (32x40)
        self.stage3 = ELANTinyBlock(128, 128, 256)                # Layers 16-21: P4/16 (32x40)
        self.mp3 = nn.MaxPool2d(kernel_size=2, stride=2)          # Layer 22:     P5/32 (16x20)
        self.stage4 = ELANTinyBlock(256, 256, 512)                # Layers 23-28: P5/32 (16x20)

        # --- Spatial Pyramid Pooling Neck (layers 29-37) ---
        self.spp = SPPCSPCTiny(512, 256, 256)                     # Layers 29-37: P5/32 (16x20)

        # --- Binary Classification Head (Global Avg + Global Max Pooling) ---
        # Combining AvgPool (global scene context) + MaxPool (localized small fire hotspots)
        # yields a 512-dim feature vector before the binary fire/no-fire logit layer.
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(256 * 2, 1)

        self._init_weights()
        if pretrained:
            self._load_pretrained_backbone()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def _load_pretrained_backbone(self):
        """Transfers COCO-pretrained weights from official yolov7-tiny.pt into layers 0-37."""
        try:
            seq = _load_official_yolov7_tiny_layers()

            # Stem (expand layer 0 from 3 RGB channels -> 4 RGB+Thermal channels)
            _copy_conv_bn(self.stem0, seq[0], expand_input_to_4ch=True)
            _copy_conv_bn(self.stem1, seq[1])

            # ELAN-tiny stages (layers 2-7, 9-14, 16-21, 23-28)
            stage_specs = [
                (self.stage1, [2, 3, 4, 5, 7]),
                (self.stage2, [9, 10, 11, 12, 14]),
                (self.stage3, [16, 17, 18, 19, 21]),
                (self.stage4, [23, 24, 25, 26, 28]),
            ]
            for stage, indices in stage_specs:
                _copy_conv_bn(stage.cv1, seq[indices[0]])
                _copy_conv_bn(stage.cv2, seq[indices[1]])
                _copy_conv_bn(stage.cv3, seq[indices[2]])
                _copy_conv_bn(stage.cv4, seq[indices[3]])
                _copy_conv_bn(stage.cv5, seq[indices[4]])

            # SPPCSPC-tiny (layers 29, 30, 35, 37)
            _copy_conv_bn(self.spp.cv1, seq[29])
            _copy_conv_bn(self.spp.cv2, seq[30])
            _copy_conv_bn(self.spp.cv3, seq[35])
            _copy_conv_bn(self.spp.cv4, seq[37])

            print("Loaded COCO-pretrained YOLOv7-tiny backbone weights (4-channel early fusion).")
        except Exception as e:
            print(f"[WARNING] Could not load pretrained YOLOv7-tiny weights ({e}). Using random init.")

    def forward_features(self, x):
        """Extracts spatial feature map of shape (Batch, 256, H/32, W/32)."""
        x = self.stem0(x)
        x = self.stem1(x)
        x = self.stage1(x)
        x = self.stage2(self.mp1(x))
        x = self.stage3(self.mp2(x))
        x = self.stage4(self.mp3(x))
        x = self.spp(x)
        return x

    def forward(self, x):
        """
        x: Tensor of shape (Batch, 4, H, W)
        Returns: logits of shape (Batch, 1)
        """
        feat = self.forward_features(x)
        avg_f = self.avg_pool(feat).flatten(1)
        max_f = self.max_pool(feat).flatten(1)
        pooled = torch.cat([avg_f, max_f], dim=1)
        return self.fc(self.dropout(pooled))


def build_model(pretrained=True):
    """
    Factory function to instantiate the 4-channel early-fusion YOLOv7-tiny model.
    """
    return EarlyFusionYOLOv7Tiny(pretrained=pretrained)
