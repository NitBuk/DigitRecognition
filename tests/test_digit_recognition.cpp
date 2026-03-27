#include <cassert>
#include <cmath>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "ImagePreview.h"
#include "MlpNetwork.h"

namespace {

constexpr float kTolerance = 1e-5f;

void expect_close(float actual, float expected, float tolerance = kTolerance) {
  assert(std::fabs(actual - expected) <= tolerance);
}

void test_matrix_ops() {
  Matrix matrix(2, 3);
  int value = 1;
  for (int i = 0; i < matrix.get_rows(); ++i) {
    for (int j = 0; j < matrix.get_cols(); ++j) {
      matrix(i, j) = static_cast<float>(value++);
    }
  }

  Matrix transposed = matrix;
  transposed.transpose();
  assert(transposed.get_rows() == 3);
  assert(transposed.get_cols() == 2);
  expect_close(transposed(0, 1), 4.0f);

  Matrix vectorized = matrix;
  vectorized.vectorize();
  assert(vectorized.get_rows() == 6);
  assert(vectorized.get_cols() == 1);
  expect_close(vectorized(4, 0), 5.0f);

  Matrix hadamard = matrix.dot(matrix);
  expect_close(hadamard(1, 2), 36.0f);

  expect_close(matrix.sum(), 21.0f);
}

void test_activation_functions() {
  Matrix matrix(1, 3);
  matrix(0, 0) = -2.0f;
  matrix(0, 1) = 0.0f;
  matrix(0, 2) = 2.0f;

  Matrix relu = activation::relu(matrix);
  expect_close(relu(0, 0), 0.0f);
  expect_close(relu(0, 2), 2.0f);

  Matrix softmax = activation::softmax(matrix);
  float sum = softmax.sum();
  expect_close(sum, 1.0f, 1e-4f);
  assert(softmax.argmax() == 2);
}

void test_dense_layer() {
  Matrix weights(2, 2);
  weights(0, 0) = 1.0f;
  weights(0, 1) = 0.0f;
  weights(1, 0) = 0.0f;
  weights(1, 1) = 1.0f;

  Matrix bias(2, 1);
  bias(0, 0) = 1.0f;
  bias(1, 0) = -3.0f;

  Dense layer(weights, bias, activation::relu);
  Matrix input(2, 1);
  input(0, 0) = 1.0f;
  input(1, 0) = 2.0f;

  Matrix output = layer(input);
  assert(output.get_rows() == 2);
  assert(output.get_cols() == 1);
  expect_close(output(0, 0), 2.0f);
  expect_close(output(1, 0), 0.0f);
}

void test_mlpnetwork_forward() {
  Matrix weights[MLP_SIZE] = {Matrix(weights_dims[0].rows, weights_dims[0].cols),
                              Matrix(weights_dims[1].rows, weights_dims[1].cols),
                              Matrix(weights_dims[2].rows, weights_dims[2].cols),
                              Matrix(weights_dims[3].rows, weights_dims[3].cols)};
  Matrix bias[MLP_SIZE] = {Matrix(bias_dims[0].rows, bias_dims[0].cols),
                           Matrix(bias_dims[1].rows, bias_dims[1].cols),
                           Matrix(bias_dims[2].rows, bias_dims[2].cols),
                           Matrix(bias_dims[3].rows, bias_dims[3].cols)};

  bias[3](7, 0) = 3.0f;

  MlpNetwork network(weights, bias);
  Matrix image(img_dims.rows, img_dims.cols);
  digit result = network(image);

  assert(result.value == 7);
  assert(result.probability > 0.5f);
}

void test_image_preview_helpers() {
  Matrix image(2, 2);
  image(0, 0) = 0.0f;
  image(0, 1) = 1.0f;
  image(1, 0) = 2.0f;
  image(1, 1) = 1.0f;

  const ImageStats stats = summarize_image(image);
  expect_close(stats.min_value, 0.0f);
  expect_close(stats.max_value, 2.0f);
  expect_close(stats.mean_value, 1.0f);
  expect_close(stats.stddev_value, 0.70710677f, 1e-4f);

  const std::string preview = render_ascii_preview(image, " .#");
  assert(preview == " .\n#.\n");

  const std::filesystem::path temp_path =
      std::filesystem::temp_directory_path() / "digit_recognition_preview_test.bin";
  {
    std::ofstream out(temp_path, std::ios::binary);
    float values[] = {0.0f, 1.0f, 2.0f, 1.0f};
    out.write(reinterpret_cast<const char*>(values), sizeof(values));
  }

  Matrix loaded = load_binary_matrix(temp_path.string(), 2, 2);
  expect_close(loaded(0, 0), 0.0f);
  expect_close(loaded(1, 0), 2.0f);
  std::filesystem::remove(temp_path);
}

}  // namespace

int main() {
  test_matrix_ops();
  test_activation_functions();
  test_dense_layer();
  test_mlpnetwork_forward();
  test_image_preview_helpers();
  std::cout << "All DigitRecognition tests passed.\n";
  return 0;
}
