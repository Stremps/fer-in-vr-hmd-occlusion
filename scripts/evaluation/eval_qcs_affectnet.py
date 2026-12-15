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
qcs_submodule_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'external', 'QCS'))
sys.path.append(qcs_submodule_dir)
# ----------------------------------------

# --- TORCH.LOAD INTERCEPTOR (FIXES HARDCODED/RELATIVE PATHS IN QCS) ---
# Prevents internal initialization errors from hardcoded pretrain paths while allowing valid checkpoints
_original_torch_load = torch.load

def patched_torch_load(f, *args, **kwargs):
    if isinstance(f, str):
        # If QCS tries to load hardcoded pretrain weights during __init__, safely bypass to avoid crashing
        if any(keyword in f for keyword in ['pretrain', 'QCS_affect', 'ir50']):
            return {}
    return _original_torch_load(f, *args, **kwargs)

torch.load = patched_torch_load
# ----------------------------------------------------------------------

# --- DUMMY CLASSES (To prevent checkpoint unpickling errors) ---
class RecorderMeter_matrix(object): pass
class RecorderMeter(object): pass
class RecorderMeter1(object): pass
class RecorderMeter_loss(object): pass
class AverageMeter(object): pass
class ProgressMeter(object): pass
# ---------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

try:
    # Import official QCS AffectNet architecture from the external submodule
    # Nota: Em alguns repositórios do QCS, o nome do arquivo pode ser QCS_7cls_affect em vez de affectnet. 
    # Se der erro de importação, altere a linha abaixo.
    from models.QCS_7cls_affectnet import pyramid_trans_expr
except ImportError as e:
    try:
        from models.QCS_7cls_affect import pyramid_trans_expr
    except ImportError as e2:
        print(f"[FATAL ERROR] Could not import QCS AffectNet models from submodule: {e2}")
        sys.exit(1)

# --- UNIVERSAL EMOTION ORDER (Paper Standardization) ---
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
    """Strips numerical prefixes (e.g., '1_Surprise' -> 'Surprise')."""
    for emotion in UNIVERSAL_EMOTION_ORDER:
        if emotion.lower() in raw_name.lower():
            return emotion
    return raw_name

def save_confusion_matrix_plot(cm, scenario_name, output_dir):
    """Generates and saves a normalized confusion matrix heatmap."""
    os.makedirs(output_dir, exist_ok=True)
    
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.divide(cm.astype('float'), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums!=0)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=UNIVERSAL_EMOTION_ORDER, yticklabels=UNIVERSAL_EMOTION_ORDER, cbar=True)
    plt.title(f"Normalized Confusion Matrix - QCS ({scenario_name})")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"cm_{scenario_name.lower()}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[OUTPUT] Confusion matrix saved to: {plot_path}")

def evaluate_scenario(model, scenario_path, device, output_dir):
    scenario_name = os.path.basename(os.path.dirname(scenario_path))
    print(f"\n{'='*50}")
    print(f"--- EVALUATING AFFECTNET SCENARIO (QCS): {scenario_name.upper()} ---")
    print(f"{'='*50}")
    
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
        # --- DICIONÁRIO FIXO AFFECTNET ---
        # No AffectNet, o ID 0 é Neutral e 1 é Happiness, diferente do RAF-DB.
        model_output_to_emotion = {
            0: "Neutral",
            1: "Happiness",
            2: "Sadness",
            3: "Surprise",
            4: "Fear",
            5: "Disgust",
            6: "Anger"
        }

        for images, labels in tqdm(dataloader, desc=f"Inference ({scenario_name})", unit="batch"):
            images = images.to(device)
            labels = labels.to(device)

            # QCS Trick: Pass Anchor image and set auxiliary quadruplet branches to None
            output = model(images, None, None, None)
            
            # Unpack se o output for uma tupla
            if isinstance(output, tuple):
                output = output[0]
                
            _, preds = torch.max(output, 1)
            
            for p, l in zip(preds.cpu().numpy(), labels.cpu().numpy()):
                # Mapeia a predição pela saída oficial do AffectNet
                pred_str = model_output_to_emotion[p]
                # Mapeia a label pelas pastas do PyTorch
                label_str = normalize_emotion_name(classes[l])
                
                all_preds_str.append(pred_str)
                all_labels_str.append(label_str)

    if len(all_preds_str) == 0:
        print("[WARNING] No predictions made. Is the folder empty?")
        return

    acc = accuracy_score(all_labels_str, all_preds_str)
    f1_macro = f1_score(all_labels_str, all_preds_str, average='macro', labels=UNIVERSAL_EMOTION_ORDER)
    conf_matrix = confusion_matrix(all_labels_str, all_preds_str, labels=UNIVERSAL_EMOTION_ORDER)
    report_str = classification_report(all_labels_str, all_preds_str, target_names=UNIVERSAL_EMOTION_ORDER, zero_division=0)

    print(f"\n=> CONSOLIDATED RESULTS ({scenario_name.upper()}):")
    print(f"Global Accuracy: {acc*100:.2f}%")
    print(f"F1-Score (Macro): {f1_macro:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    report_file = os.path.join(output_dir, f"report_{scenario_name.lower()}.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(f"Dataset: AffectNet+ | Model: QCS | Scenario: {scenario_name.upper()}\n")
        f.write(f"Global Accuracy: {acc*100:.2f}%\n")
        f.write(f"F1-Score (Macro): {f1_macro:.4f}\n\n")
        f.write("Classification Report (Universal Order):\n")
        f.write(report_str)
        f.write("\nRaw Confusion Matrix (Universal Order):\n")
        f.write(np.array2string(conf_matrix))
    
    print(f"[OUTPUT] Text report saved to: {report_file}")
    save_confusion_matrix_plot(conf_matrix, scenario_name, output_dir)

def run_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[SYSTEM] Starting QCS (AffectNet) evaluation on device: {str(device).upper()}")

    model = pyramid_trans_expr(img_size=224, num_classes=7)
    
    # Relative path pointing to weights inside external/QCS/checkpoint/
    weights_path = os.path.abspath(os.path.join(qcs_submodule_dir, "checkpoint", "qcs_affectnet7.pth"))
    
    if not os.path.exists(weights_path):
        print(f"[FATAL ERROR] Weights file not found at: {weights_path}")
        print("Please ensure 'qcs_affectnet7.pth' is placed inside 'external/QCS/checkpoint/'")
        return

    print(f"[SYSTEM] Loading pretrained weights from: {weights_path}...")
    # Use _original_torch_load directly to bypass our pretrain interceptor for the real checkpoint
    checkpoint = _original_torch_load(weights_path, map_location=device, weights_only=False)
    
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    new_state_dict = { (k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items() }

    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()

    base_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'processed_datasets', 'AffectNet'))
    output_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'results', 'QCS', 'AffectNet'))
    
    # --- BUSCA DINÂMICA DE CENÁRIOS ---
    if not os.path.exists(base_dir):
        print(f"[FATAL ERROR] Datasets directory not found: {base_dir}")
        return
        
    scenarios = []
    for folder_name in os.listdir(base_dir):
        # Para AffectNet+, o subdiretório das imagens processadas é o 'val'
        scenario_val_path = os.path.join(base_dir, folder_name, "val")
        if os.path.isdir(scenario_val_path):
            scenarios.append(scenario_val_path)
            
    if not scenarios:
        print(f"[WARNING] No scenarios with 'val' split found in {base_dir}")
        return

    print(f"[INFO] Found {len(scenarios)} scenarios to evaluate: {[os.path.basename(os.path.dirname(s)) for s in scenarios]}")

    for scenario in scenarios:
        evaluate_scenario(model, scenario, device, output_dir)

if __name__ == "__main__":
    run_pipeline()