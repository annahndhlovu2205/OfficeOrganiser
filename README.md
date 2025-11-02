# Office-Goods Classifier

Project Overview:

This project implements a deep learning model (MobileNetV2) to classify common office items: Bottle, Glasses, Mouse, Mug, Notebook, and stapler. 
The model can be trained, evaluated, and used for single-image or live camera inference to assist an office organiser robot in identifying objects.

Installation Instructions:

1. Install Python 3.10+ (tested on Python 3.11).
2. Create and activate a virtual environment:

   ```
   python -m venv venv
   venv\Scripts\activate       # Windows
   source venv/bin/activate    # Linux/Mac
   ```
3. Install required packages:

   ```
   pip install torch torchvision opencv-python scikit-learn numpy
   ```
4. Ensure your dataset folder structure:

   ```
   Dataset/
       Train/
           Bottle/
           Glasses/
           Mouse/
           Mug/
           Notebook/
           Stapler/
       Validate/
       Test/
   ```
5. Place the Python scripts (`train_classifier.py`, `evaluate_model.py`, etc.) in a `Src` folder.

How to Run:

* Training and Evaluation:

  ```
  python train_classifier.py
  python evaluate_model.py
  ```
* Single Image Prediction:

  ```
  python evaluate_model.py
  Select mode (file/camera/none): file
  Enter image file path: C:\path\to\image.jpg
  ```
* Live Camera Prediction:

  ```
  python evaluate_model.py
  Select mode (file/camera/none): camera
  ```

  Press `q` to quit the live camera window.

Expected Outputs:

* Predicted class label and confidence score (e.g., `Notebook, Confidence: 0.84`).
* During live camera mode, a bounding box is drawn around the center of the camera frame with prediction overlay.

Test Results (held-out test set):

* Accuracy: 0.8670
* Macro-F1 Score: 0.7407

Confusion Matrix:
 [[17  0  2  0  3  0]
 [ 0  0  1  8  1  1]
 [ 0  0 36  0  4  0]
 [ 1  0  1 40  1  0]
 [ 0  0  0  0 36  0]
 [ 1  0  0  0  1 34]]

Classification Report:
               precision    recall  f1-score   support

      Bottle       0.89      0.77      0.83        22
     Glasses       0.00      0.00      0.00        11
       Mouse       0.90      0.90      0.90        40
         Mug       0.83      0.93      0.88        43
    Notebook       0.78      1.00      0.88        36
     Stapler       0.97      0.94      0.96        36

    accuracy                           0.87       188
   macro avg       0.73      0.76      0.74       188
weighted avg       0.82      0.87      0.84       188

Troubleshooting:

* Camera not opening: Ensure no other apps are using the webcam and that the correct camera index is selected in `cv2.VideoCapture(0)`.
* Image not read: Verify the file path is correct and the image exists.
* Package errors: Ensure you installed all dependencies in the activated virtual environment.

Git Instructions:

1. Initialize git in your project folder:

   ```
   git init
   git add .
   git commit -m "Initial commit"
   ```
2. Push to GitHub or GitLab:

   ```
   git remote add origin <your-repo-url>
   git push -u origin main
   ```
3. Tag your release:

   ```
   git tag v1.0
   git push origin v1.0
   ```
Repository Links:
- GitHub: https://github.com/annahndhlovu2205/OfficeOrganiser (tag: v1.0)
- GitLab: https://gitlab.com/annahndhlovu2205/officeorganiser (tag: v1.0)
