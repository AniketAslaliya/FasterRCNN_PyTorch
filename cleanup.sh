#!/bin/bash

echo "🧹 Cleaning up debug and temporary files..."

# Remove debug scripts
rm -f debug_scores.py
rm -f check_model_weights.py
rm -f test_single_modality.py
rm -f validate_dataset.py

# Remove old/backup model files
rm -f model/faster_rcnn_old.py
rm -f model/faster_rcnn_debug.py
rm -f model/faster_rcnn_final.py
rm -f model/*.backup

# Remove old logs
rm -f training.log
rm -f training_simple.log

# Remove old checkpoints (keep only final and every 5 epochs)
cd cssa_llvip
rm -f epoch_*.pth 2>/dev/null
cd ..

# Remove old visualizations
rm -rf visualizations 2>/dev/null

# Remove pycache
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null

echo "✅ Cleanup complete!"
echo ""
echo "📁 Remaining structure:"
tree -L 2 -I '__pycache__|*.pyc|.ipynb_checkpoints' || ls -la
