# EmoScan AI: Multimodal Emotion Recognition

Flask app that predicts emotion from English text, English/Hindi/Telugu speech and video.
Project description: [readme.txt](readme.txt).

## Run locally (Windows, Python 3.10)

This repository uses Git LFS. Install it before cloning (`git lfs install`).

```powershell
cd FRONTEND
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -c "import nltk; [nltk.download(p) for p in ('punkt','punkt_tab','stopwords','wordnet')]"
.\venv\Scripts\python.exe -X utf8 -m flask --app app run
```

Open http://127.0.0.1:5000 and register an account.

## Layout

- `FRONTEND/` web app and the models it loads
- `BACKEND/` training notebooks, models and datasets
- `Dataset/` dataset source links

## Datasets

| Used for | File | Source |
|---|---|---|
| English text | `BACKEND/Text/.../emotion analysis based on text english Dataset.zip` | https://www.kaggle.com/datasets/simaanjali/emotion-analysis-based-on-text |
| English audio | `BACKEND/Audio/.../English audio dataset.zip` | RAVDESS (Livingstone & Russo, 2018), CC BY-NC-SA 4.0, https://zenodo.org/records/1188976 |
| Telugu audio | `BACKEND/Audio/.../BESD.zip` | https://www.kaggle.com/datasets/pranuthi19/bilingual-emotion-speech-datasetbesd |
| Hindi audio | `BACKEND/Audio/.../hindi_dataset.zip` | https://www.kaggle.com/datasets/vishlb/speech-emotion-recognition-hindi |
| Video | `BACKEND/Video/.../final*.zip` | see `readme.txt` for class names |

The datasets belong to their authors and keep their original licences.
Speaker details have been removed from the Hindi archive.

## Known limitations

- SHAP and Grad-CAM are not implemented in the app. The video heatmap is drawn from detection boxes.
- Text scores are relative scores, not calibrated probabilities.
- `python app.py` starts Flask in debug mode on all network interfaces, with a placeholder secret key.
  Use the `flask run` command above.
