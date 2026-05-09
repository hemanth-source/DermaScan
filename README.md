# Skin Disease and Melanoma Detection (skin-melon)

Educational demo: train on HAM10000 and serve predictions via Django.

## Quick steps
1. Install Python 3.10+ and CUDA-enabled PyTorch if training on GPU.
2. `pip install -r requirements.txt`
3. Prepare data:
   - Place images in `data/images/` with filenames `<image_id>.jpg`
   - Place HAM metadata CSV at `data/HAM10000_metadata.csv`
4. Train:
   `python ml/train.py --csv data/HAM10000_metadata.csv --imgdir data/images --save_dir saved_models --epochs 10`
5. Start web server:
   `python manage.py migrate`
   `python manage.py runserver`
6. Open http://127.0.0.1:8000/

**WARNING:** Not for clinical use.
