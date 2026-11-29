# Face Mask Detection Experiment

This Colab prototype loads labeled images from Google Drive, converts them to 64 × 64 grayscale images, extracts Histogram of Oriented Gradients (HOG) features, and trains a scikit-learn Linear SVM. The image test scans across multiple scales and draws boxes where the classifier predicts label `1`.

## Inputs and current status

- The dataset must be arranged in class subfolders. The loader assigns numeric labels from the directory listing, so the intended meaning of label `1` depends on that ordering.
- The Colab export [facemaskdetection.py](facemaskdetection.py) requires accompanying images and local Drive paths.
- Before running the full workflow, add the missing `joblib` import, supply a model filename, fix the scope of `load_model`, and adapt the HOG calls if the installed scikit-image version rejects `multichannel`.
- The current test draws positive detections. The code does not assign explicit mask and no-mask labels to those boxes.
