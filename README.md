# Face-Rekog

Simple face recognition demo using OpenCV (LBPH) and a webcam.

## Contents
- `src/` — scripts: `collect_images.py`, `train_model.py`, `recognize.py`, `recognition.py`
- `dataset/` — collected face images (ignored from git)
- `embeddings/` — trained model + labels (ignored from git)

## Quick start
1. Create and activate a Python virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Collect images for a person:

```powershell
python src\collect_images.py
```

4. Train the model:

```powershell
python src\train_model.py
```

5. Run live recognition:

```powershell
python src\recognize.py
```

## Notes
- The project uses OpenCV LBPH via `opencv-contrib-python`.
- Update `src\aws\upload.py` with your `BUCKET_NAME` if you plan to use S3.

## GitHub
To publish this repository on GitHub:

1. Create a new GitHub repo (or use `gh` CLI):

```powershell
gh repo create REPO_NAME --public --source=. --remote=origin --push
```

2. Or add remote manually and push:

```powershell
git remote add origin https://github.com/USERNAME/REPO_NAME.git
git push -u origin main
```

Replace `REPO_NAME` and `USERNAME` accordingly.
