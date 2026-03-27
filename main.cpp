#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include "MlpNetwork.h"

namespace {

void load_matrix_from_file(const std::string& path, Matrix& matrix) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Failed to open file: " + path);
  }
  file >> matrix;
}

void print_usage(const char* program_name) {
  std::cerr << "Usage:\n"
            << "  " << program_name
            << " w1.bin w2.bin w3.bin w4.bin b1.bin b2.bin b3.bin b4.bin [image.bin]\n"
            << "\n"
            << "If image.bin is omitted, the program will prompt for the path.\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 9 && argc != 10) {
    print_usage(argv[0]);
    return 1;
  }

  try {
    Matrix weights[MLP_SIZE] = {Matrix(weights_dims[0].rows, weights_dims[0].cols),
                                Matrix(weights_dims[1].rows, weights_dims[1].cols),
                                Matrix(weights_dims[2].rows, weights_dims[2].cols),
                                Matrix(weights_dims[3].rows, weights_dims[3].cols)};
    Matrix bias[MLP_SIZE] = {Matrix(bias_dims[0].rows, bias_dims[0].cols),
                             Matrix(bias_dims[1].rows, bias_dims[1].cols),
                             Matrix(bias_dims[2].rows, bias_dims[2].cols),
                             Matrix(bias_dims[3].rows, bias_dims[3].cols)};

    for (int i = 0; i < MLP_SIZE; ++i) {
      load_matrix_from_file(argv[1 + i], weights[i]);
      load_matrix_from_file(argv[5 + i], bias[i]);
    }

    std::string image_path;
    if (argc == 10) {
      image_path = argv[9];
    } else {
      std::cout << "Enter the path to a 28x28 binary image matrix: ";
      if (!std::getline(std::cin, image_path) || image_path.empty()) {
        throw std::runtime_error("No image path provided.");
      }
    }

    Matrix image(img_dims.rows, img_dims.cols);
    load_matrix_from_file(image_path, image);

    MlpNetwork network(weights, bias);
    const digit result = network(image);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Prediction: " << result.value << '\n'
              << "Confidence: " << result.probability << '\n';
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }

  return 0;
}
