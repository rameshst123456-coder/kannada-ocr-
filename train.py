import os

try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader
    import timm
except ModuleNotFoundError as e:
    missing = e.name
    print(f"ERROR: Python package '{missing}' is not installed.")
    print("Install dependencies with:")
    print("  .venv\\Scripts\\python.exe -m pip install torch torchvision timm tqdm")
    print("Then rerun: .venv\\Scripts\\python.exe Img\\train.py")
    raise

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    tqdm = None

# =================================
# SETTINGS
# =================================

DATASET_PATH = r"C:/Users/Ramesh/OneDrive/Desktop/kannada_charecters/kannada_dataset"
BATCH_SIZE = 16
EPOCHS = 10
IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =================================
# DATA AUGMENTATION (TRAIN)
# =================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    
    transforms.Grayscale(num_output_channels=3),

    transforms.RandomRotation(10),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.05,0.05),
        scale=(0.9,1.1)
    ),

    transforms.RandomApply([
        transforms.GaussianBlur(3)
    ], p=0.3),

    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.2, contrast=0.2)
    ], p=0.3),

    transforms.ToTensor()
])

# =================================
# VALIDATION TRANSFORM
# =================================

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

# =================================
# LOAD DATASET
# =================================

dataset = ImageFolder(DATASET_PATH)

num_classes = len(dataset.classes)

print("Total classes:", num_classes, flush=True)

# =================================
# SPLIT DATA
# =================================

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = torch.utils.data.random_split(
    dataset, [train_size, val_size]
)

train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform = val_transform

# =================================
# DATALOADERS
# =================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

# =================================
# MODEL DEFINITIONS
# =================================

def create_resnet():

    model = timm.create_model(
        "resnet50",
        pretrained=True,
        num_classes=num_classes
    )

    return model.to(DEVICE)

def create_swin():

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=True,
        num_classes=num_classes
    )

    return model.to(DEVICE)

# =================================
# TRAIN FUNCTION
# =================================

def train_model(model):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        progress_iter = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", unit="batch") if tqdm else train_loader
        batch_count = 0

        for images, labels in progress_iter:
            batch_count += 1

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            if tqdm:
                progress_iter.set_postfix(loss=total_loss / batch_count)

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} Loss: {avg_loss:.4f}", flush=True)

# =================================
# EVALUATION
# =================================

def evaluate(model):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        progress_iter = tqdm(val_loader, desc="Validation", unit="batch") if tqdm else val_loader

        for images, labels in progress_iter:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs,1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if tqdm:
                progress_iter.set_postfix(acc=100 * correct / total)

    acc = 100 * correct / total if total > 0 else 0

    print("Validation Accuracy:", f"{acc:.2f}%", flush=True)

# =================================
# TRAIN RESNET50
# =================================

print("Training ResNet50")

resnet_model = create_resnet()

train_model(resnet_model)

evaluate(resnet_model)

torch.save(resnet_model.state_dict(),"resnet50_kannada.pth")

# =================================
# TRAIN SWIN TRANSFORMER
# =================================

print("Training Swin Transformer", flush=True)

swin_model = create_swin()

train_model(swin_model)

evaluate(swin_model)

torch.save(swin_model.state_dict(),"swin_kannada.pth")