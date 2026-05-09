import torch
import torch.nn as nn
import timm

class ConvBackbone(nn.Module):
    def __init__(self, backbone_name='convnext_base', pretrained=True):
        super().__init__()
        model = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool='')
        self.feature_extractor = model
        # timm stores feature channels in model.num_features in many models
        self.out_ch = getattr(model, 'num_features', None)
        if self.out_ch is None:
            # fallback
            self.out_ch = 768

    def forward(self, x):
        return self.feature_extractor.forward_features(x)  # B, C, H, W

class SmallTransformerHead(nn.Module):
    def __init__(self, in_channels, num_classes, patch_size=(7,7), n_layers=2, n_heads=4, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.patch_h, self.patch_w = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        # We'll project flattened patch vectors into token_dim
        self.token_dim = in_channels  # keep token dimension same as channels for simplicity

        # projection layer will be created lazily when we know patch flattened size
        self.proj = None

        self.cls_token = nn.Parameter(torch.randn(1,1,self.token_dim))
        self.pos_embed = None

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.token_dim, nhead=n_heads, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(self.token_dim)
        self.head = nn.Sequential(
            nn.Linear(self.token_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, fmap):
        # fmap: B, C, H, W
        B, C, H, W = fmap.shape
        ph, pw = self.patch_h, self.patch_w
        assert H % ph == 0 and W % pw == 0, f"feature map must be divisible by patch size {ph}x{pw}, got {H}x{W}"
        nh, nw = H // ph, W // pw

        # Split into patches
        fmap = fmap.view(B, C, nh, ph, nw, pw)
        fmap = fmap.permute(0,2,4,3,5,1).contiguous()  # B, nh, nw, ph, pw, C
        fmap = fmap.view(B, nh*nw, ph*pw*C)  # B, tokens, flattened_patch

        if self.proj is None:
            # create projection layer matching flattened patch dim -> token_dim
            self.proj = nn.Linear(fmap.shape[-1], self.token_dim).to(fmap.device)

        tokens = self.proj(fmap)  # B, T, D
        cls_token = self.cls_token.expand(B, -1, -1).to(tokens.device)
        tokens = torch.cat([cls_token, tokens], dim=1)  # B, 1+T, D

        if (self.pos_embed is None) or (self.pos_embed.shape[1] != tokens.shape[1]):
            self.pos_embed = nn.Parameter(torch.randn(1, tokens.shape[1], self.token_dim).to(tokens.device))

        tokens = tokens + self.pos_embed
        tokens = self.transformer(tokens)
        cls = tokens[:, 0]
        out = self.norm(cls)
        logits = self.head(out)
        return logits

class SkinClassifier(nn.Module):
    def __init__(self, backbone_name='convnext_base', num_classes=7, pretrained=True, patch_size=(7,7)):
        super().__init__()
        self.backbone = ConvBackbone(backbone_name=backbone_name, pretrained=pretrained)
        self.head = SmallTransformerHead(in_channels=self.backbone.out_ch, num_classes=num_classes, patch_size=patch_size)

    def forward(self, x):
        fmap = self.backbone(x)
        logits = self.head(fmap)
        return logits
