# Purrdict
Purrdict is a demo cv project that showcases few-shot embedding with pytorch. The project preprocesses the input dataset with common image augmentation techniques that provide rotation and angle tolerance. The older sliding window technique, not SAM, is used for Bounding Box Detection. Batch encoding has yet to be added.

Typical thresholds:
0.80–0.85 for flexible items
0.85–0.90 for rigid items

List of Object Categories (cat breeds and others) we're trying to detect and label:
- Bengal
- British Short hair
- Maine Coon
- Siamese
- Sunglasses
- Coffee Mugs

# Recommended Setup
To run this project a gpu that can run CUDA is required. See https://docs.nvidia.com/cuda/cuda-quick-start-guide/index.html#windows for installation instructions.

Virtual environment install and startup on Windows:
```
python3 -m venv venv
./venv/Scripts/activate
pip install -r requirements.txt
```
Virtual environment install and startup on linux:
```bash
python3 -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

If you need to clear and reinstall the venv on Linux:
```
rm -rf venv
sudo apt update
sudo apt install python3 python3-venv python3-pip python3-full -y
python3 -m venv venv
source venv/bin/activate
which python
which pip
pip install -r requirements.txt
pip list
```

Exit the venv:
```
deactivate
```

Restart/Startup the venv on Windows:
```
./venv/Scripts/activate
```
Restart/Startup the the venv on Linux:
```
source venv/Scripts/activate
```

# Creating and Running the Model
To generate embeddings:
```
python src/build_reference.py
```

To detect objects and place Boxes and Labels on an image:
```
python run.py test/<testfilename>
```