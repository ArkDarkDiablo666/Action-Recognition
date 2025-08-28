import torch
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

if __name__ == '__main__':
    # Kiểm tra GPU availability và thông tin chi tiết
    print("=== THÔNG TIN THIẾT BỊ ===")
    print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"GPU {i} Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    print(f"Current GPU: {torch.cuda.current_device()}")
else:
    print("CUDA không khả dụng - sẽ sử dụng CPU")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device được sử dụng: {device}")
print("=" * 40)

# Thông số huấn luyện cho binary classification (normal vs violent)
num_classes = 2  # normal (0) và violent (1)
batch_size = 16  # Tăng batch size cho binary classification
epochs = 30
learning_rate = 0.001

# Chuẩn bị dataset
data_dir = r"D:\Action"

# Transform cho EfficientNetV2 với data augmentation
train_transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomResizedCrop(384, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Transform cho validation (không có augmentation)
val_transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Dataset với 2 classes: normal và violent
dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)

# Kiểm tra class mapping
print("=== THÔNG TIN DATASET ===")
print(f"Classes: {dataset.classes}")
print(f"Class to index: {dataset.class_to_idx}")
print(f"Total samples: {len(dataset)}")

# Đếm số lượng samples trong mỗi class
class_counts = {}
for _, label in dataset.samples:
    class_name = dataset.classes[label]
    class_counts[class_name] = class_counts.get(class_name, 0) + 1

for class_name, count in class_counts.items():
    print(f"{class_name}: {count} samples")
print("=" * 40)

# Chia dataset thành train/validation (80/20)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

# Áp dụng transform khác nhau cho train và validation
val_dataset.dataset.transform = val_transform

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")

# Load EfficientNetV2-S với pretrained weights cho better performance
model = models.efficientnet_v2_s(weights='IMAGENET1K_V1')

# Thay đổi classifier cuối cho binary classification
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model = model.to(device)

print(f"\nModel: EfficientNetV2-S (Pretrained)")
print(f"Classifier input features: {model.classifier[1].in_features}")
print(f"Output classes: {num_classes}")

# Loss function với class weights để xử lý imbalanced data
criterion = nn.CrossEntropyLoss()

# Optimizer với learning rate scheduler
optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# Lists để lưu training history
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

def evaluate_model(model, dataloader, criterion, device):
    """Evaluate model trên validation set"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy, all_predictions, all_labels

# Training loop
print("\n=== BẮT ĐẦU TRAINING ===")
best_val_acc = 0
best_model_state = None

for epoch in range(epochs):
    # Training phase
    model.train()
    running_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_dataloader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # Tính accuracy
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # In progress mỗi 100 batches
        if batch_idx % 100 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_dataloader)}, '
                  f'Loss: {loss.item():.4f}')
    
    # Tính training metrics
    train_loss = running_loss / len(train_dataloader)
    train_acc = 100 * correct / total
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)
    
    # Validation phase
    val_loss, val_acc, val_predictions, val_labels = evaluate_model(model, val_dataloader, criterion, device)
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)
    
    # Update learning rate
    scheduler.step()
    
    # Lưu best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_state = model.state_dict().copy()
    
    print(f"Epoch {epoch+1}/{epochs}")
    print(f"Train - Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%")
    print(f"Val   - Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%")
    print(f"Current LR: {optimizer.param_groups[0]['lr']:.6f}")
    print("-" * 50)

print(f"\nBest Validation Accuracy: {best_val_acc:.2f}%")

# Load best model
model.load_state_dict(best_model_state)

# Final evaluation
print("\n=== ĐÁNH GIÁ CUỐI CÙNG ===")
val_loss, val_acc, val_predictions, val_labels = evaluate_model(model, val_dataloader, criterion, device)

# Classification report
class_names = ['normal', 'violent']
print("\nClassification Report:")
print(classification_report(val_labels, val_predictions, target_names=class_names))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(val_labels, val_predictions)
print(f"{'':>10} {'Predicted':>20}")
print(f"{'Actual':>10} {'Normal':>10} {'Violent':>10}")
print(f"{'Normal':>10} {cm[0][0]:>10} {cm[0][1]:>10}")
print(f"{'Violent':>10} {cm[1][0]:>10} {cm[1][1]:>10}")

# Tính precision, recall, f1-score cho violent class
if len(np.unique(val_labels)) > 1:
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(val_labels, val_predictions, average=None)
    print(f"\nDetailed Metrics:")
    print(f"Normal  - Precision: {precision[0]:.3f}, Recall: {recall[0]:.3f}, F1: {f1[0]:.3f}")
    print(f"Violent - Precision: {precision[1]:.3f}, Recall: {recall[1]:.3f}, F1: {f1[1]:.3f}")

# Lưu model
print("\n=== LƯU MODEL ===")
# Lưu state dict
torch.save(model.state_dict(), r"D:\ava_violence_detector_efficientnetv2.pth")
print("Đã lưu model state dict vào ava_violence_detector_efficientnetv2.pth")

# Lưu full model
torch.save(model, r"D:\ava_violence_detector_efficientnetv2_full.pth")
print("Đã lưu full model vào ava_violence_detector_efficientnetv2_full.pth")

# Lưu thông tin training
training_info = {
    'model_name': 'EfficientNetV2-S',
    'num_classes': num_classes,
    'class_names': class_names,
    'class_to_idx': dataset.class_to_idx,
    'best_val_accuracy': best_val_acc,
    'train_losses': train_losses,
    'train_accuracies': train_accuracies,
    'val_losses': val_losses,
    'val_accuracies': val_accuracies,
    'violent_actions': [
        'fight_hit_a_person',
        'grab_a_person', 
        'hit_an_object',
        'kick_a_person',
        'kick_an_object',
        'push_another_person',
        'shoot',
        'throw'
    ]
}

torch.save(training_info, r"D:\ava_violence_detector_info.pth")
print("Đã lưu thông tin training vào ava_violence_detector_info.pth")

print(f"\nTraining hoàn thành!")
print(f"Final Validation Accuracy: {val_acc:.2f}%")