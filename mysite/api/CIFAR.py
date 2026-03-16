from fastapi import FastAPI, UploadFile, File, HTTPException, APIRouter
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
from pathlib import Path

cifar_image_app  = APIRouter(prefix='/cifar_predict', tags=['CIFAR'])


BASE_DIR = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "model3.pth"


class CifarClassification(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )

  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CifarClassification()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

@cifar_image_app.post('/')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='Файл не добавлен')

        img = Image.open(io.BytesIO(image_data)).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': classes[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
