# Assistive Visual Question Answering using OpenCLIP with Answerability Detection

## Project Overview

This project implements an Assistive Visual Question Answering (VQA) system for the VizWiz dataset. The goal is to answer questions about images captured by blind or visually impaired users while identifying questions that cannot be answered from the image.

The system follows a two-stage pipeline:

1. **Answerability Detection** – Predicts whether a question can be answered from the image.
2. **Answer Prediction** – Predicts the correct answer for answerable questions.

A frozen OpenCLIP encoder is used to extract multimodal image and text embeddings, while lightweight neural classifiers are trained for downstream tasks.

---

## Features

- OpenCLIP image and text feature extraction
- Frozen vision-language encoder
- Binary answerability classifier
- Multi-class answer classifier
- Confidence-based selective prediction
- Strict pipeline evaluation
- Calibration and confidence analysis
- Error analysis for incorrect predictions

---

## Dataset

This project uses the **VizWiz VQA Dataset**.

Dataset:
https://vizwiz.org/tasks-and-datasets/vqa/

Download the dataset and place it in the following structure:

```
dataset/
│
├── train/
├── val/
├── train.json
└── val.json
```

The dataset is **not included** in this repository.

---

## Model Architecture

```
Image
      \
       \
        ---> OpenCLIP Image Encoder ----\
                                         \
                                          --> Feature Fusion --> Stage 1
                                         /                        (Answerability)
Question                                /
      \                                /
       ---> OpenCLIP Text Encoder -----/

                         |
                         |
                         v

                Stage 2 Answer Classifier

                         |
                         |
                         v

              Confidence-based Prediction
```

---

## Pipeline

### Stage 1

Predicts whether the question is answerable.

Output:

- Answerable
- Unanswerable

---

### Stage 2

If Stage 1 predicts the question is answerable, the second classifier predicts the final answer from the answer vocabulary.

---

### Confidence Filtering

Predictions with confidence below the selected threshold are returned as:

```
uncertain
```

This improves reliability by avoiding low-confidence predictions.

---

## Technologies Used

- Python
- PyTorch
- OpenCLIP
- NumPy
- Matplotlib
- Scikit-learn
- Pillow
- Google Colab

---



## Running the Project

1. Download the VizWiz dataset.
2. Place the dataset in the required folder.
3. Open the notebook:

```
Assistive_VQA_Final_Project.ipynb
```

4. Run all cells sequentially.

---

## Evaluation Metrics

The project reports:

- Stage 1 Accuracy
- Stage 2 Top-1 Accuracy
- Strict Pipeline Accuracy
- Coverage
- Accepted Accuracy
- Confidence Distribution
- Calibration Analysis

---

## Repository Structure

```
Assistive-VQA-OpenCLIP/

│
├── Assistive_VQA_Final_Project.ipynb
├── README.md
├── requirements.txt
├── answer_vocab.json
├── assets/
└── models/
```

---

## Future Improvements

- Larger OpenCLIP models
- Better calibration methods
- OCR integration
- Transformer-based answer classifier
- Improved reranking strategies

---


