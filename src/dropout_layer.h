//
// File:        dropout_layer.h
// Description: interface of dropout layer
// Author:      Haris Wang
//
#include <stdlib.h>

// PyTorch-style dropout: zeroes ~prob fraction of units and rescales the
// kept units by 1/(1-prob) (inverted dropout) when is_training is nonzero;
// a no-op (identity) when is_training is 0, matching nn.Dropout's eval mode.
void dropout(float *x, float prob, int units, int is_training);
