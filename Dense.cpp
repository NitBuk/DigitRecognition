// Dense.cpp
#include "Dense.h"

// Constructs a Dense layer with the given weights, bias, and activation.
Dense::Dense(Matrix weights, Matrix bias, ActivationFunction activation)
    : weights_(weights), bias_(bias), activation_(activation) {
  if (weights_.get_rows() != bias_.get_rows() || bias_.get_cols() != 1) {
    throw std::length_error(LENGTH_ERROR);
  }
}

// Returns the weights of the layer.
Matrix Dense::operator()(const Matrix& input) const {
  if (input.get_rows() != weights_.get_cols() || input.get_cols() != 1) {
    throw std::out_of_range(OUT_OF_RANGE_ERROR);
  }
  if (bias_.get_rows() != weights_.get_rows()) {
    throw std::out_of_range(OUT_OF_RANGE_ERROR);
  }

  Matrix result = weights_ * input;
  try {
    result += bias_;
    result = activation_(result);
  } catch (const std::exception& e) {
    throw std::runtime_error(RUN_TIME_ERROR);
  }
  return result;
}
