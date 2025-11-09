import torch
import segmentation_models_pytorch as smp
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2, os
import numpy as np

# Resolve paths relative to this script
BASE_DIR = os.path.dirname(__file__)
IMG_DIR = os.path.join(BASE_DIR, "data", "processed", "images", "test_images_copy")
MASK_DIR = os.path.join(BASE_DIR, "data", "processed", "masks", "test_masks_copy")

# Custom Dataset
class WoundDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.imgs = sorted(os.listdir(img_dir))
        self.img_dir = img_dir
        self.mask_dir = mask_dir

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        fname = self.imgs[idx]
        img = cv2.imread(os.path.join(self.img_dir, fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype('float32') / 255.0
        mask = cv2.imread(os.path.join(self.mask_dir, fname), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 128).astype('float32')

        img = np.transpose(img, (2,0,1))  # CHW
        return torch.tensor(img), torch.tensor(mask).unsqueeze(0)

# Dataset + Loader
dataset = WoundDataset(IMG_DIR, MASK_DIR)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# Model (U-Net with ResNet encoder)
model = smp.Unet(encoder_name="resnet34", in_channels=3, classes=1, encoder_weights="imagenet")
loss_fn = smp.losses.DiceLoss(smp.losses.BINARY_MODE)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Training loop
for epoch in range(5):  # Increase to 20–50 later
    model.train()
    epoch_loss = 0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        loss = loss_fn(preds, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {epoch_loss/len(loader)}")
    os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/unet_wound.pth")
print("Model trained and saved")
