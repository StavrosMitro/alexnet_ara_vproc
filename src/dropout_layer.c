//
// File:        dropout_layer.c
// Description: Implementation of dropout layer
// Author:      Haris Wang
//
#include <stdlib.h>
#include <math.h>
#include <pthread.h>
#include "dropout_layer.h"

void dropout(float *x, float prob, int units, int is_training)
{
    /**
     * PyTorch-style (inverted) dropout regularization
     *
     * Input:
     *      x           [units]
     *      prob        prob~(0,1)
     *      is_training when 0, this is a no-op (matches nn.Dropout eval mode)
     * Output:
     *      x   [units]
     * */
    if (!is_training || prob <= 0) return;

    float keep_prob = 1.0f - prob;
    for (int i = 0; i < units; i++)
    {
        if (rand()%100 < prob*100)
            x[i] = 0;
        else
            x[i] /= keep_prob;   // rescale kept units so E[output] is unchanged
    }
}
