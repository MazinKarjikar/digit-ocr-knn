#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <optional>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <unordered_map>
#include <algorithm>
#include <chrono>
using namespace std;
using Label = uint8_t;

struct Image;

unsigned int read_int(ifstream& f);
Label read_byte(ifstream& f);
vector<Image> read_images(const string& filename, optional<const unsigned int> max_images = nullopt);
vector<Label> read_labels(const string& filename, optional<const unsigned int> max_labels = nullopt);
vector<Label> make_predictions(vector<Image>& train_images, vector<Label>& train_labels, vector<Image>& test_images);
float calculate_prediction_accuracy(vector<Label>& test_labels, vector<Label>& predicted_labels);

struct Image {
    vector<Label> pixels;
};

int main () {

    // To time the algorithm.
    auto start = chrono::high_resolution_clock::now();

    string DATA_DIR = "data/";

    string TRAIN_IMAGES_FILENAME = DATA_DIR + "train-images-idx3-ubyte";
    string TRAIN_LABELS_FILENAME = DATA_DIR + "train-labels-idx1-ubyte";
    string TEST_IMAGES_FILENAME  = DATA_DIR + "t10k-images-idx3-ubyte";
    string TEST_LABELS_FILENAME  = DATA_DIR + "t10k-labels-idx1-ubyte";

    const unsigned int MAX_TRAIN_SAMPLES = 10'000;
    const unsigned int MAX_TEST_SAMPLES  = 1000;

    // Read in the MNIST-formatted data.
    vector<Image> train_images = read_images(TRAIN_IMAGES_FILENAME, MAX_TRAIN_SAMPLES);
    vector<Label> train_labels = read_labels(TRAIN_LABELS_FILENAME, MAX_TRAIN_SAMPLES);

    vector<Image> test_images  = read_images(TEST_IMAGES_FILENAME, MAX_TEST_SAMPLES);
    vector<Label> test_labels  = read_labels(TEST_LABELS_FILENAME, MAX_TEST_SAMPLES);

    // Make the predictions.
    vector<Label> predictions = make_predictions(train_images, train_labels, test_images);

    // Calculate and print the accuracy of the predictions.
    float accuracy = calculate_prediction_accuracy(test_labels, predictions);

    // Calculate the time it took.
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;

    cout << "Training on " << MAX_TRAIN_SAMPLES << " images and classifying the first "
         << MAX_TEST_SAMPLES << " test images took " << elapsed.count() << " seconds.\n";
    cout << "The accuracy of the digit recognition machine learning algorithm is " << accuracy * 100 << "%!\n";
}

// Reads and returns a 4-byte unsigned int from the MNIST file stream in big endian format.
unsigned int read_int(ifstream& f) {
    unsigned char bytes[4];
    f.read((char*)bytes, 4);

    unsigned int integer = (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
    return integer;
}

// Calculates the Euclidean distance between two images.
float dist(Image& a, Image& b) {
    float distance = 0.0;
    for (int i = 0; i < (int) a.pixels.size(); i++) {
        int diff = a.pixels[i] - b.pixels[i];
        distance += diff * diff;
    }
    return sqrt(distance);
};

// Calculates all of the pair-wise distances between the training images and the test image.
vector<float> get_image_distances(vector<Image>& train_images, Image& test_image) {
    vector<float> distances;
    for (Image& image : train_images) distances.push_back(dist(image, test_image));
    return distances;
}

// Uses the k-nearest-neighbors algorithm to classify the label of the test image.
Label knn_prediction(vector<Image>& train_images, vector<Label>& train_labels, Image& test_image, int k) {
    vector<float> image_distances = get_image_distances(train_images, test_image);

    // pair the distances with their labels (0 - 9)
    vector<pair<float, Label>> distance_label_idx_pairs;
    for(int i = 0; i < (int) train_images.size(); i++) {
        distance_label_idx_pairs.emplace_back(image_distances[i], train_labels[i]);
    }

    sort(distance_label_idx_pairs.begin(), distance_label_idx_pairs.end());

    Label prediction = 0;
    int prediction_frequency = 0;
    unordered_map<Label, int> label_frequency;

    // from the nearest k neighbors, calculate the most frequent label
    for(int i = 0; i < min(k, (int) distance_label_idx_pairs.size()); i++) {
        auto& [_, label] = distance_label_idx_pairs[i];
        label_frequency[label]++;
        if (label_frequency[label] > prediction_frequency) {
            prediction = label;
            prediction_frequency = label_frequency[label];
        }
    }

    return prediction;
}

// Uses knn to classify/predict each test image's label.
vector<Label> make_predictions(vector<Image>& train_images, vector<Label>& train_labels, vector<Image>& test_images) {

    int k = 5; // hyperparameter for knn
    vector<Label> predictions;
    for (Image& image : test_images) predictions.push_back(
        knn_prediction(train_images, train_labels, image, k)
    );

    return predictions;
}


float calculate_prediction_accuracy(vector<Label>& test_labels, vector<Label>& predicted_labels) {
    int total_predictions   = predicted_labels.size();
    int correct_predictions = 0;

    for(int i = 0; i < total_predictions; i++) correct_predictions += test_labels[i] == predicted_labels[i];

    return (float) correct_predictions / total_predictions;
}

// Reads and returns a 1-byte unsigned int from the MNIST file stream.
Label read_byte(ifstream& f) {
    uint8_t b;
    f.read(reinterpret_cast<char*>(&b), 1);
    return b;
}

// Reads Images from an MNIST-format file.
vector<Image> read_images(const string& filename, optional<const unsigned int> max_images) {
    ifstream f(filename, ios::binary);
    unsigned char magic_number[4]; // unused magic number from MNIST format
    f.read((char*)magic_number, 4);

    unsigned int n_images = read_int(f);
    if (max_images) n_images = min(n_images, *max_images);

    unsigned int n_rows = read_int(f);
    unsigned int n_cols = read_int(f);

    vector<Image> images;
    for (int i = 0; i < n_images; i++) {
        Image image = Image();
        for (int r = 0; r < n_rows; r++) {
            for (int c = 0; c < n_cols; c++) {
                image.pixels.push_back(read_byte(f));
            }
        }
        images.push_back(image);
    }

    return images;
}

// Reads labels from an MNIST-format file.
vector<Label> read_labels(const string& filename, optional<const unsigned int> max_labels) {
    ifstream f(filename, ios::binary);
    unsigned char magic_number[4]; // unused magic number from MNIST format
    f.read((char*)magic_number, 4);

    unsigned int n_labels = read_int(f);
    if (max_labels) n_labels = min(n_labels, *max_labels);

    vector<Label> labels;
    for (int i = 0; i < n_labels; i++) {
        labels.push_back(read_byte(f));
    }

    return labels;
}

