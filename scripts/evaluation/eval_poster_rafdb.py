# --- PYTORCH MODERN COMPATIBILITY PATCH ---
import sys
import os
import types
import collections.abc
import torch

torch_six = types.ModuleType('torch._six')
torch_six.container_abcs = collections.abc
sys.modules['torch._six'] = torch_six
# ------------------------------------------

# --- DYNAMIC SUBMODULE PATH INJECTION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
poster_submodule_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'external', 'POSTER_V2'))
sys.path.append(poster_submodule_dir)
# ----------------------------------------

# --- TORCH.LOAD INTERCEPTOR (FIXES HARDCODED/RELATIVE PATHS IN POSTER++) ---
# This automatically redirects broken internal paths like 'C:\Users\86187\...' or './models/pretrain/...'
# to the correct submodule location without editing third-party code.
_original_torch_load = torch.load

def patched_torch_load(f, *args, **kwargs):
    if isinstance(f, str):
        filename = os.path.basename(f)
        if filename in ['mobilefacenet_model_best.pth.tar', 'ir50.pth']:
            correct_path = os.path.join(poster_submodule_dir, 'models', 'pretrain', filename)
            if os.path.exists(correct_path):
                return _original_torch_load(correct_path, *args, **kwargs)
            else:
                print(f"\n[FATAL ERROR] Pretrained backbone not found at: {correct_path}")
                print(f"Please ensure you downloaded '{filename}' into 'external/POSTER_V2/models/pretrain/'")
                sys.exit(1)
    return _original_torch_load(f, *args, **kwargs)

torch.load = patched_torch_load
# ---------------------------------------------------------------------------

# --- DUMMY CLASSES (To prevent POSTER++ internal unpickling errors) ---
class RecorderMeter(object): pass
class RecorderMeter1(object): pass
# ----------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

try:
    from models.PosterV2_7cls import pyramid_trans_expr2
except ImportError as e:
    print(f"[FATAL ERROR] Could not import POSTER++ models from submodule: {e}")
    sys.exit(1)

# --- UNIVERSAL EMOTION ORDER (Paper Standardization) ---
# Enforces identical row/column order across all datasets and models
UNIVERSAL_EMOTION_ORDER = [
    "Surprise", 
    "Fear", 
    "Disgust", 
    "Happiness", 
    "Sadness", 
    "Anger", 
    "Neutral"
]

def normalize_emotion_name(raw_name):
    """Strips numerical prefixes if any, mapping to standard names."""
    for emotion in UNIVERSAL_EMOTION_ORDER:
        if emotion.lower() in raw_name.lower():
            return emotion
    return raw_name

def save_confusion_matrix_plot(cm, scenario_name, output_dir):
    """Generates and saves a normalized confusion matrix heatmap."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Normalize by row (true labels) with zero-division protection
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.divide(cm.astype('float'), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums!=0)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=UNIVERSAL_EMOTION_ORDER, yticklabels=UNIVERSAL_EMOTION_ORDER, cbar=True)
    plt.title(f"Normalized Confusion Matrix - POSTER++ ({scenario_name})")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"cm_{scenario_name}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[OUTPUT] Confusion matrix saved to: {plot_path}")

def evaluate_scenario(model, scenario_path, device, output_dir):
    scenario_name = os.path.basename(os.path.dirname(scenario_path))
    print(f"\n{'='*60}")
    print(f"--- EVALUATING RAF-DB SCENARIO: {scenario_name.upper()} ---")
    print(f"{'='*60}")
    
    transformations = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        dataset = datasets.ImageFolder(root=scenario_path, transform=transformations)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0) 
    except Exception as e:
        print(f"[ERROR] Could not load images from {scenario_path}: {e}")
        return

    classes = dataset.classes
    all_preds_str = []
    all_labels_str = []

    print(f"[INFO] Reading images from: {scenario_path}...")
    
    with torch.no_grad():
        # Dicionário Fixo de Saída do POSTER++ treinado no RAF-DB
        model_output_to_emotion = {
            0: "Surprise",
            1: "Fear",
            2: "Disgust",
            3: "Happiness",
            4: "Sadness",
            5: "Anger",
            6: "Neutral"
        }

        for images, labels in tqdm(dataloader, desc=f"Inference ({scenario_name})", unit="batch"):
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            if isinstance(output, tuple):
                output = output[0]
                
            _, preds = torch.max(output, 1)
            
            for p, l in zip(preds.cpu().numpy(), labels.cpu().numpy()):
                # O modelo é lido através do dicionário oficial dele
                pred_str = model_output_to_emotion[p]
                # A label (pasta original) é lida pelas classes do PyTorch
                label_str = normalize_emotion_name(classes[l])
                
                all_preds_str.append(pred_str)
                all_labels_str.append(label_str)

    if len(all_preds_str) == 0:
        print("[WARNING] No predictions made. Is the folder empty?")
        return

    # Calculate metrics enforced by UNIVERSAL_EMOTION_ORDER
    acc = accuracy_score(all_labels_str, all_preds_str)
    f1_macro = f1_score(all_labels_str, all_preds_str, average='macro', labels=UNIVERSAL_EMOTION_ORDER)
    conf_matrix = confusion_matrix(all_labels_str, all_preds_str, labels=UNIVERSAL_EMOTION_ORDER)
    report_str = classification_report(all_labels_str, all_preds_str, target_names=UNIVERSAL_EMOTION_ORDER, zero_division=0)

    print(f"\n=> CONSOLIDATED RESULTS ({scenario_name}):")
    print(f"Global Accuracy: {acc*100:.2f}%")
    print(f"F1-Score (Macro): {f1_macro:.4f}")

    # Save reports and plots
    os.makedirs(output_dir, exist_ok=True)
    report_file = os.path.join(output_dir, f"report_{scenario_name}.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(f"Dataset: RAF-DB | Model: POSTER++ | Scenario: {scenario_name}\n")
        f.write(f"Global Accuracy: {acc*100:.2f}%\n")
        f.write(f"F1-Score (Macro): {f1_macro:.4f}\n\n")
        f.write("Classification Report (Universal Order):\n")
        f.write(report_str)
        f.write("\nRaw Confusion Matrix (Universal Order):\n")
        f.write(np.array2string(conf_matrix))
    
    save_confusion_matrix_plot(conf_matrix, scenario_name, output_dir)

def run_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[SYSTEM] Starting POSTER++ (RAF-DB) evaluation on device: {str(device).upper()}")

    model = pyramid_trans_expr2(img_size=224, num_classes=7)
    weights_path = os.path.abspath(os.path.join(poster_submodule_dir, "checkpoint", "raf-db-model_best.pth"))
    
    if not os.path.exists(weights_path):
        print(f"[FATAL ERROR] Weights file not found at: {weights_path}")
        return

    print(f"[SYSTEM] Loading pretrained weights from: {weights_path}...")
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    new_state_dict = { (k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items() }

    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()

    base_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'processed_datasets', 'RAF-DB'))
    output_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'results', 'POSTER_V2', 'RAF-DB'))
    
    # --- BUSCA DINÂMICA DE CENÁRIOS ---
    if not os.path.exists(base_dir):
        print(f"[FATAL ERROR] Datasets directory not found: {base_dir}")
        return
        
    scenarios = []
    for folder_name in os.listdir(base_dir):
        # Para RAF-DB, o subdiretório das imagens processadas é o 'test'
        scenario_test_path = os.path.join(base_dir, folder_name, "test")
        if os.path.isdir(scenario_test_path):
            scenarios.append(scenario_test_path)
            
    if not scenarios:
        print(f"[WARNING] No scenarios with 'test' split found in {base_dir}")
        return

    print(f"[INFO] Found {len(scenarios)} scenarios to evaluate: {[os.path.basename(os.path.dirname(s)) for s in scenarios]}")

    for scenario in scenarios:
        evaluate_scenario(model, scenario, device, output_dir)

if __name__ == "__main__":
    run_pipeline()