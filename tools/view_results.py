import json
import sys

results_file = "cssa_llvip/training_results.json"

try:
    with open(results_file) as f:
        data = json.load(f)
except:
    print(f"❌ No results file found: {results_file}")
    sys.exit(1)

print("\n" + "="*70)
print("📊 TRAINING RESULTS SUMMARY")
print("="*70)
print(f"Started: {data['start_time']}")
print(f"Total epochs: {len(data['epochs'])}")
print("\n")

# Find best
best = max(data['epochs'], key=lambda x: x['ap50'])

print("🏆 Best Performance:")
print(f"  Epoch:     {best['epoch']}")
print(f"  AP@0.50:   {best['ap50']*100:.2f}%")
print(f"  AP@0.75:   {best['ap75']*100:.2f}%")
print(f"  mAP:       {best['map']*100:.2f}%")
print(f"  Precision: {best['precision']*100:.2f}%")
print(f"  Recall:    {best['recall']*100:.2f}%")

print("\n📈 Last 5 Epochs:")
for ep in data['epochs'][-5:]:
    print(f"  Epoch {ep['epoch']:2d}: AP50={ep['ap50']*100:.2f}%, "
          f"mAP={ep['map']*100:.2f}%, Loss={ep['loss']:.4f}")

print("\n" + "="*70 + "\n")
