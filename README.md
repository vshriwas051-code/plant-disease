# plant-disease
it is a project which consist of a model which is trained to detect the disease present in the plant.
Based on your uploaded project, your code is much more advanced than a basic CNN classifier. It includes **RGB→HSI conversion, CLAHE enhancement, K-Means segmentation, GLCM texture extraction, statistical feature extraction, and SVM classification**. 

You can add the following sections to your **README.md**.

---

## ✨ Key Features

* Automatic plant leaf disease detection from images.
* Image preprocessing using Gaussian Blur and CLAHE.
* RGB to HSI color space conversion for better disease segmentation.
* K-Means clustering to isolate infected regions.
* Automatic Region of Interest (ROI) selection.
* Extraction of GLCM texture features.
* Statistical feature extraction (Mean, Variance, Entropy, Kurtosis, Skewness).
* HSI color feature extraction.
* Disease classification using an SVM (Support Vector Machine).
* Disease area percentage calculation.
* Visualization of every processing stage.
* Demo mode with synthetic leaf images for testing without a dataset. 

---

## 🔄 Working Pipeline

```
Leaf Image
     │
     ▼
Image Preprocessing
     │
     ▼
RGB → HSI Conversion
     │
     ▼
Contrast Enhancement (CLAHE)
     │
     ▼
Gaussian Noise Removal
     │
     ▼
K-Means Image Segmentation
     │
     ▼
Disease Region Selection
     │
     ▼
Feature Extraction
(GLCM + Statistical + HSI)
     │
     ▼
SVM Classification
     │
     ▼
Disease Prediction
     │
     ▼
Disease Area Percentage
     │
     ▼
Visualization & Result
```

---

## 🔬 Image Processing Techniques

The project performs several preprocessing operations before classification:

* Image resizing
* Contrast enhancement using CLAHE
* Histogram Equalization
* Gaussian Blur
* RGB to HSI color conversion
* K-Means image segmentation
* Automatic disease region extraction

These techniques improve image quality and help isolate diseased regions for more accurate classification. 

---

## 📊 Extracted Features

The model uses a combination of texture, statistical, and color features.

### GLCM Texture Features

* Contrast
* Correlation
* Homogeneity
* Energy
* Dissimilarity

### Statistical Features

* Mean
* Standard Deviation
* Variance
* Entropy
* Kurtosis
* Skewness

### HSI Color Features

* Mean Hue
* Mean Saturation
* Mean Intensity

These 14 features are combined into a feature vector used by the SVM classifier. 

---

## 🌿 Diseases Detected

The current implementation detects the following diseases:

* Alternaria Alternata
* Anthracnose
* Bacterial Blight
* Cercospora Leaf Spot

The system predicts the disease class along with a confidence score. 

---

## 📈 Output

For every prediction, the system displays:

* Predicted Disease Name
* Confidence Score
* Disease Area Percentage
* Segmentation Result
* ROI (Region of Interest)
* HSI Channels
* Cluster Images
* Final Visualization

---

## 💻 Command Line Usage

Run demo mode:

```bash
python plant_disease_detector.py
```

Predict a single image:

```bash
python plant_disease_detector.py --image leaf.jpg
```

Predict all images inside a folder:

```bash
python plant_disease_detector.py --folder images/
```

Train the model using a real dataset:

```bash
python plant_disease_detector.py --real
```

Display result plots:

```bash
python plant_disease_detector.py --show
```

---

## 📁 Project Architecture

```
Input Leaf Image
        │
        ▼
Preprocessing
        │
        ▼
HSI Conversion
        │
        ▼
K-Means Segmentation
        │
        ▼
ROI Extraction
        │
        ▼
Feature Extraction
        │
        ▼
SVM Classifier
        │
        ▼
Disease Prediction
        │
        ▼
Visualization & Report
```

---

## 🚀 Future Scope

* Deep Learning (CNN/ResNet) based classification
* Mobile application deployment
* Real-time camera detection
* Disease treatment recommendations
* Cloud-based prediction service
* IoT-enabled smart farming
* Multi-language interface
* Detection of additional crop diseases

---

## 📌 Why This Project?

Early detection of plant diseases helps farmers reduce crop losses and improve productivity. By combining image processing and machine learning, this project provides an efficient and automated approach for identifying plant diseases without requiring expert knowledge.

---

These additions accurately reflect the functionality implemented in your uploaded code and will make your GitHub repository look much more complete and professional. 
