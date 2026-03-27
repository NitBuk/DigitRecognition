#include "ImagePreview.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {

float clamp01(float value) {
  return std::max(0.0f, std::min(1.0f, value));
}

char shade_for_value(float value, const ImageStats& stats, const std::string& ramp) {
  if (ramp.empty()) {
    throw std::runtime_error(RUN_TIME_ERROR);
  }
  if (ramp.size() == 1 || std::fabs(stats.max_value - stats.min_value) < EPSILON) {
    return ramp[ramp.size() / 2];
  }

  const float normalized = clamp01((value - stats.min_value) / (stats.max_value - stats.min_value));
  std::size_t index = static_cast<std::size_t>(normalized * static_cast<float>(ramp.size() - 1) + 0.5f);
  if (index >= ramp.size()) {
    index = ramp.size() - 1;
  }
  return ramp[index];
}

}  // namespace

Matrix load_binary_matrix(const std::string& path, int rows, int cols) {
  Matrix matrix(rows, cols);
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Failed to open file: " + path);
  }
  file >> matrix;
  return matrix;
}

ImageStats summarize_image(const Matrix& image) {
  if (image.get_rows() < 1 || image.get_cols() < 1) {
    throw std::runtime_error(RUN_TIME_ERROR);
  }

  ImageStats stats;
  stats.min_value = image(0, 0);
  stats.max_value = image(0, 0);
  double total = 0.0;
  double total_square = 0.0;

  for (int row = 0; row < image.get_rows(); ++row) {
    for (int col = 0; col < image.get_cols(); ++col) {
      const float value = image(row, col);
      stats.min_value = std::min(stats.min_value, value);
      stats.max_value = std::max(stats.max_value, value);
      total += value;
      total_square += static_cast<double>(value) * value;
    }
  }

  const double count = static_cast<double>(image.get_rows() * image.get_cols());
  stats.mean_value = static_cast<float>(total / count);
  const double variance = std::max(0.0, (total_square / count) - (total / count) * (total / count));
  stats.stddev_value = static_cast<float>(std::sqrt(variance));
  return stats;
}

std::string render_ascii_preview(const Matrix& image, const std::string& ramp) {
  const ImageStats stats = summarize_image(image);
  std::ostringstream preview;

  for (int row = 0; row < image.get_rows(); ++row) {
    for (int col = 0; col < image.get_cols(); ++col) {
      preview << shade_for_value(image(row, col), stats, ramp);
    }
    preview << '\n';
  }

  return preview.str();
}

void print_image_preview(const Matrix& image, std::ostream& out) {
  const ImageStats stats = summarize_image(image);

  out << "Image preview\n";
  out << "Dimensions: " << image.get_rows() << 'x' << image.get_cols() << '\n';
  out << std::fixed << std::setprecision(6);
  out << "Min: " << stats.min_value << '\n';
  out << "Max: " << stats.max_value << '\n';
  out << "Mean: " << stats.mean_value << '\n';
  out << "Stddev: " << stats.stddev_value << '\n';
  out << "ASCII preview:\n";
  out << render_ascii_preview(image);
}
