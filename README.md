# Leaf disease detection

Finds infected patches on a photo of a leaf, measures how much of the leaf is affected, and prepares the features needed to classify the disease.

![Result panel for one sample leaf](results/demo_Anthracnose.png)

## Status

| Part | State |
| --- | --- |
| Cleaning up the image and separating infected patches | Working |
| Measuring the affected area | Working |
| Extracting 14 colour, texture and statistical features | Working |
| Naming the disease | Not reliable yet |

The included model was trained on placeholder numbers, not on real leaf photos, so it currently gives the same answer for every sample. It needs training on a real, labelled dataset (see [Train on real photos](#train-on-real-photos)).

## How it works

1. **Prepare the image.** Resize it, improve the contrast with CLAHE, and reduce noise with a Gaussian blur.
2. **Change the colour space.** Convert RGB to HSI, where brown and yellow patches stand out from green tissue.
3. **Separate the patches.** K-means groups the pixels into three clusters, and a colour score picks the one most likely to be infected.
4. **Measure.** Work out what share of the leaf is affected.
5. **Extract features.** Five GLCM texture features, six statistical features and three HSI colour features.
6. **Classify.** An SVM with an RBF kernel predicts the disease and a confidence score.

It is set up for four diseases: Alternaria alternata, anthracnose, bacterial blight and Cercospora leaf spot.

## Run it

```bash
git clone https://github.com/vshriwas051-code/plant-disease.git
cd plant-disease
pip install -r requirements.txt

python plant_disease_detector.py                    # demo with generated leaves
python plant_disease_detector.py --image leaf.jpg   # one photo
python plant_disease_detector.py --folder images/   # a folder of photos
```

Result images are saved in `results/`. Add `--show` to open them on screen.

## Train on real photos

Put labelled photos in this structure:

```
dataset/
  Alternaria_Alternata/
  Anthracnose/
  Bacterial_Blight/
  Cercospora_Leaf_Spot/
```

Then run:

```bash
python plant_disease_detector.py --real
```

This trains a new model, prints its test accuracy and replaces `models/svm_model.pkl`.

## Next steps

- Train on a public leaf disease dataset and publish the accuracy
- Add a "healthy" class
- Compare the SVM with a small neural network

## Built with

Python, OpenCV, scikit-image, scikit-learn, NumPy and Matplotlib.

## Credit

The method follows a research paper by Padmavathi C, Sapthagiri College, Bengaluru, as credited in the script.
