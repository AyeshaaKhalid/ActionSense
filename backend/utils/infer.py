import os, json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

class CNN_LSTM_Classifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])  # (B,512,7,7)
        self.lstm = nn.LSTM(512, 256, batch_first=True)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, h, w = feat.shape
        seq = feat.permute(0, 2, 3, 1).contiguous().view(b, h*w, c)  # (B,49,512)
        _, (hn, _) = self.lstm(seq)
        return self.fc(hn[-1])

def load_model(model_dir: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pth_path = os.path.join(model_dir, "actionsense_recognition.pth")
    idx2_path = os.path.join(model_dir, "idx_to_class.json")

    if not os.path.isfile(pth_path):
        raise FileNotFoundError(f"Missing model: {pth_path}")
    if not os.path.isfile(idx2_path):
        raise FileNotFoundError(f"Missing mapping: {idx2_path}")

    idx_to_class = json.load(open(idx2_path, "r", encoding="utf-8"))

    ckpt = torch.load(pth_path, map_location=device)
    img_size = ckpt.get("img_size", 224)
    num_classes = ckpt.get("num_classes", len(idx_to_class))

    model = CNN_LSTM_Classifier(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])

    return model, tf, idx_to_class, device, img_size

def predict_image(model, tf, idx_to_class, device, image_path: str):
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)[0]
        idx = int(torch.argmax(probs).item())
        conf = float(probs[idx].item())

    label = idx_to_class[str(idx)]
    caption = "A person is " + label.replace("_", " ") + "."
    return {"label": label, "confidence": conf, "caption": caption}
