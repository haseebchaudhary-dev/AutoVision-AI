# ResNet50 Training Report

- **Created (UTC):** 2026-12-08T17:50:28.873425+00:00
- **Device:** cuda
- **Training images:** 2,436
- **Validation images:** 530
- **Held-out test images:** 544 (not used for model selection)
- **Input size:** 256 × 256
- **Batch size:** 16
- **Best stage:** full_finetune
- **Best epoch in stage:** 9
- **Best checkpoint:** `/content/mydrive/MyDrive/Vehicle_Make_Model_Project/models/resnet50_best.pth`
- **Checkpoint size:** 90.13 MB

## Best validation metrics at checkpoint selection

- Macro F1: 0.9767
- Accuracy: 0.9792
- Loss: 0.4657

## Final validation recheck of the saved checkpoint

- Macro F1: 0.9767
- Accuracy: 0.9792
- Loss: 0.4657

## Training setup

- ImageNet-pretrained ResNet50; final fully-connected layer replaced with 19 outputs.
- Stage 1: train classification head only.
- Stage 2: fine-tune layer4 and classification head.
- Stage 3: fine-tune the full network with lower backbone learning rate.

## Files generated

- `models/resnet50_best.pth` — best checkpoint with weights and class/config metadata.
- `training_history.csv` — per-epoch training and validation metrics.
- `training_curves.png` — loss, accuracy, and macro-F1 curves.
- `resnet50_model_config.json` — model architecture and inference configuration.