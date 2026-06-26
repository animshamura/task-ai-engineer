import sys
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from model import get_resnet

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

def predict(image_path, model_path='cifar10_resnet.pth'):
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet()
    
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found. Please run train.py first.")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error processing image: {e}")
        return

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        confidence, predicted_idx = torch.max(probabilities, 0)

    print("\n" + "="*30)
    print(f" Prediction for: {os.path.basename(image_path)}")
    print("="*30)
    print(f"Class:      {CLASSES[predicted_idx.item()].upper()}")
    print(f"Confidence: {confidence.item() * 100:.2f}%")
    print("="*30)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python app.py <path_to_image.jpg>")
    else:
        predict(sys.argv[1])
