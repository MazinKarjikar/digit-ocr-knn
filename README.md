# Digit OCR using KNN in C++

A minimal handwritten-digit recognizer using **k-Nearest Neighbors** on the **MNIST** dataset.

Everything needed to run the application is included in this repository.

## Features
- Loads MNIST images/labels directly from the provided binary files
- Implements a simple K-NN classifier in modern **C++20**
- Prints model accuracy and runtime
- No external libraries required

## Requirements
- C++20 compiler (e.g. g++/clang++)
- Standard library only
- MNIST files already included in the project

## Build
Clone the repository:
```bash
git clone https://github.com/MazinKarjikar/digit-ocr-knn.git
cd digit-ocr-knn
```
Compile (using g++ compiler as an example):
```bash
g++ -std=c++20 -O2 ocr.cpp -o ocr
```
## Run
```bash
./ocr
```
