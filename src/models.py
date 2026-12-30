import os
os.environ.setdefault("HF_HOME", "/content/.cache/huggingface")
os.environ.setdefault("TORCH_HOME", "/content/.cache/torch")
import timm

# batch = images per step | heavy = freeze the old layers for the first epochs
# amp = faster mixed precision (off where it gave NaN for your friend)
MODELS = {
    "mobilenetv3_small_100": {"batch": 48, "heavy": False, "amp": True},
    "efficientnet_b0":       {"batch": 32, "heavy": False, "amp": False},
    "resnet50":              {"batch": 24, "heavy": True,  "amp": False},
    "vgg16":                 {"batch": 16, "heavy": True,  "amp": True},
}
FREEZE_EPOCHS = 2

def build_model(name, pretrained=True):
    """ImageNet-trained model with a new last layer that outputs 4 classes."""
    return timm.create_model(name, pretrained=pretrained, num_classes=4)

def set_backbone_trainable(model, trainable):
    """False = only the new last layer learns. True = every layer learns."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in model.get_classifier().parameters():
        p.requires_grad = True
