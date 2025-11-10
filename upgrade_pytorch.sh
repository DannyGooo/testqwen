#!/bin/bash

# PyTorch 2.5.1 Upgrade Script for Qwen3-VL Training
# This script upgrades PyTorch from 2.4.1 to 2.5.1 to fix torch.cpu.amp.autocast deprecation warnings

echo "================================================"
echo "PyTorch 2.5.1 Upgrade Script"
echo "================================================"
echo ""

# Step 1: Backup current environment
echo "Step 1: Creating backup of current environment..."
pip freeze > requirements_backup_$(date +%Y%m%d_%H%M%S).txt
echo "✓ Backup saved to requirements_backup_$(date +%Y%m%d_%H%M%S).txt"
echo ""

# Step 2: Uninstall current PyTorch
echo "Step 2: Uninstalling current PyTorch packages..."
pip uninstall -y torch torchvision torchaudio
echo "✓ Current PyTorch packages uninstalled"
echo ""

# Step 3: Install PyTorch 2.5.1 with CUDA 12.1
echo "Step 3: Installing PyTorch 2.5.1 with CUDA 12.1 support..."
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
echo "✓ PyTorch 2.5.1 installed"
echo ""

# Step 4: Reinstall flash-attn from source for compatibility
echo "Step 4: Reinstalling flash-attn for compatibility..."
pip uninstall -y flash-attn
pip install flash-attn==2.7.3 --no-build-isolation
echo "✓ flash-attn reinstalled"
echo ""

# Step 5: Verify installation
echo "Step 5: Verifying installation..."
echo ""
python -c "
import torch
import torchvision
import torchaudio

print('PyTorch Installation Status:')
print(f'  torch version: {torch.__version__}')
print(f'  torchvision version: {torchvision.__version__}')
print(f'  torchaudio version: {torchaudio.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  CUDA version: {torch.version.cuda}')
    print(f'  GPU device: {torch.cuda.get_device_name(0)}')

# Test flash-attn import
try:
    import flash_attn
    print(f'  flash-attn version: {flash_attn.__version__} ✓')
except ImportError as e:
    print(f'  flash-attn import failed: {e} ✗')
"

echo ""
echo "================================================"
echo "PyTorch upgrade complete!"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Run the validation script: python validate_pytorch_upgrade.py"
echo "2. Test your training script to confirm deprecation warnings are gone"
echo ""
echo "If you encounter issues, rollback with:"
echo "  pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121"
echo "  pip install flash-attn==2.7.3 --no-build-isolation"