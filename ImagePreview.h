#ifndef IMAGE_PREVIEW_H
#define IMAGE_PREVIEW_H

#include <iosfwd>
#include <string>

#include "Matrix.h"

struct ImageStats {
  float min_value;
  float max_value;
  float mean_value;
  float stddev_value;
};

Matrix load_binary_matrix(const std::string& path, int rows, int cols);
ImageStats summarize_image(const Matrix& image);
std::string render_ascii_preview(const Matrix& image, const std::string& ramp = " .:-=+*#%@");
void print_image_preview(const Matrix& image, std::ostream& out);

#endif  // IMAGE_PREVIEW_H
