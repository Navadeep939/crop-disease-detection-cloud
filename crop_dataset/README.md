# Crop Dataset

Place your images into the class folders:

- `crop_dataset/healthy/` for healthy leaf images
- `crop_dataset/diseased/` for diseased leaf images

After adding images, train the model:

```bash
source "/Users/navadeep/Documents/New project/.venv/bin/activate"
python "/Users/navadeep/Documents/New project/train_model.py" --data "/Users/navadeep/Documents/New project/crop_dataset" --epochs 8
```
