//
// File:        train.c
// Description: Implementation of functions related to training
// Author:      Haris Wang
//
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
// #include <assert.h>
#include <string.h>
#include "alexnet.h"
#include "weights.h"
#ifdef SPIKE
#include <printf.h>
#elif defined ARA_LINUX
#include <stdio.h>
#else
#include "printf.h"
#endif

#define MAX(a,b) (((a) > (b)) ? (a) : (b))
#define MIN(a,b) (((a) < (b)) ? (a) : (b))

// #define LEARNING_RATE 0.001
#define LEARNING_RATE 0.00001

#ifdef SHOW_OP_TIME
#ifndef ALEXNET_TIMER_HZ
#define ALEXNET_TIMER_HZ 1000000000ULL
#endif

#ifndef ALEXNET_USE_RDCYCLE_TIMER
#define ALEXNET_USE_RDCYCLE_TIMER 0
#endif

typedef struct {
    uint64_t tv_sec;
    uint64_t tv_nsec;
} alexnet_timer_t;

static inline void alexnet_timer_now(alexnet_timer_t *tp)
{
#if ALEXNET_USE_RDCYCLE_TIMER
    uint64_t cycles = 0;
    asm volatile ("rdcycle %0" : "=r"(cycles));
    tp->tv_sec = cycles / ALEXNET_TIMER_HZ;
    tp->tv_nsec = ((cycles % ALEXNET_TIMER_HZ) * 1000000000ULL) / ALEXNET_TIMER_HZ;
#else
    static uint64_t soft_ticks = 0;
    soft_ticks++;
    tp->tv_sec = soft_ticks / ALEXNET_TIMER_HZ;
    tp->tv_nsec = soft_ticks % ALEXNET_TIMER_HZ;
#endif
}
#endif

#ifndef ALEXNET_MAX_STEPS
#define ALEXNET_MAX_STEPS 0
#endif

#if defined(ALEXNET_LAYER_LOGS) && !defined(SPIKE)
#define ALEXNET_LOG_LAYER(...) printf_(__VA_ARGS__)
#else
#define ALEXNET_LOG_LAYER(...)
#endif

#ifndef ALEXNET_STATIC_MAX_BATCH
#ifdef ALEXNET_BATCHSIZE
#define ALEXNET_STATIC_MAX_BATCH ALEXNET_BATCHSIZE
#else
#define ALEXNET_STATIC_MAX_BATCH 2
#endif
#endif

#define FC_INPUT_UNITS 2048
#define FC_OUTPUT_UNITS 512
#define FC_TOTAL_SAMPLES 4

#if defined(SET_CEL) && defined(SET_MSE)
#error "Define only one loss flag: SET_CEL or SET_MSE"
#endif

#if !defined(SET_CEL) && !defined(SET_MSE)
#define SET_MSE
#endif

static float d_fc1_weights[FC_INPUT_UNITS * FC_OUTPUT_UNITS];

static float d_fc1_bias[FC_OUTPUT_UNITS];
static float d_fc1_output_buf[ALEXNET_STATIC_MAX_BATCH * FC_OUTPUT_UNITS];

static float mse_targets_buf[ALEXNET_STATIC_MAX_BATCH * FC_OUTPUT_UNITS];

#define ALEXNET_MAX_BACKWARD_UNITS \
    MAX(MAX(MAX(MAX(MAX(MAX(MAX(MAX(MAX(MAX(MAX(MAX( \
        FC7_LAYER, \
        FC6_LAYER), \
        C5_CHANNELS * POOLING5_L * POOLING5_L), \
        C5_CHANNELS * FEATURE5_L * FEATURE5_L), \
        C4_CHANNELS * FEATURE5_L * FEATURE5_L), \
        C4_CHANNELS * FEATURE4_L * FEATURE4_L), \
        C3_CHANNELS * FEATURE4_L * FEATURE4_L), \
        C3_CHANNELS * FEATURE3_L * FEATURE3_L), \
        C2_CHANNELS * POOLING2_L * POOLING2_L), \
        C2_CHANNELS * FEATURE2_L * FEATURE2_L), \
        C1_CHANNELS * POOLING1_L * POOLING1_L), \
        C1_CHANNELS * FEATURE1_L * FEATURE1_L), \
        IN_CHANNELS * FEATURE0_L * FEATURE0_L)

// Shared ping-pong buffers for inter-layer gradient propagation.
static float d_grad_ping_0[ALEXNET_STATIC_MAX_BATCH * FC_INPUT_UNITS];

static float train_input_buf[ALEXNET_STATIC_MAX_BATCH * FC_INPUT_UNITS];
static int train_batch_Y_buf[ALEXNET_STATIC_MAX_BATCH];
static int train_preds_buf[ALEXNET_STATIC_MAX_BATCH];

static float test_input_buf[ALEXNET_STATIC_MAX_BATCH * FC_INPUT_UNITS];
static int test_batch_Y_buf[ALEXNET_STATIC_MAX_BATCH];
static int test_preds_buf[ALEXNET_STATIC_MAX_BATCH];

static void zero_f32(float *buf, int n)
{
    memset(buf, 0, (size_t)n * sizeof(float));
}


static uint64_t checksum_bytes(const unsigned char *bytes, size_t len)
{
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t checksum_f32(const float *arr, size_t n)
{
    return checksum_bytes((const unsigned char *)arr, n * sizeof(float));
}

static uint64_t checksum_i32(const int *arr, size_t n)
{
    return checksum_bytes((const unsigned char *)arr, n * sizeof(int));
}


static float cross_entropy_loss(float *delta_preds, const float *preds, const int *labels, int units, int BATCH_SIZE)
{
    /**
     * Cross Entropy backward
     * 
     * Input:
     *      preds       [BATCH_SIZE, units]
     *      labels      [BATCH_SIZE]
     * Output:
     *      delta_preds [BATCH_SIZE, units]  (per-sample gradients)
     * */
    float ce_loss = 0;
    for (int p = 0; p < BATCH_SIZE; p++)
    {
        // find max for numerical stability (log-sum-exp trick)
        register float max_val = preds[p*units];
        for (int i = 1; i < units; i++)
            if (preds[i+p*units] > max_val) max_val = preds[i+p*units];

        register float esum = 0;
        for (int i = 0; i < units; i++)
            esum += exp(preds[i+p*units] - max_val);

        ce_loss += 0 - log(exp(preds[labels[p]+p*units] - max_val) / esum);

        for (int i = 0; i < units; i++)
        {
            if (labels[p] == i) {
                delta_preds[p * units + i] = exp(preds[i+p*units] - max_val) / esum - 1;
            }else {
                delta_preds[p * units + i] = exp(preds[i+p*units] - max_val) / esum;
            } 
        }
    }
    ce_loss /= BATCH_SIZE;
    ALEXNET_LOG_LAYER("cross entropy loss computed\n");
    return ce_loss;
}


static float v_fc1_weights[FC_INPUT_UNITS * FC_OUTPUT_UNITS];
static float v_fc1_bias[FC_OUTPUT_UNITS];



static inline void CLIP(float *x, float down, float up)
{
    *x = MIN(up, MAX(down, *x));
}

static void momentum_sgd(float *w, float *v_w, float *d_w, int units)
{
    /**
     * momentum stochastic gradient descent
     * 
     * Input:
     *      w   [units]
     *      v_w [units]
     *      d_w [units]
     * Output:
     *      w   [units]
     *      v_w [units]
     * */     
    for (int i = 0; i < units; i++)
    {
        v_w[i] = 0.9 * v_w[i] - LEARNING_RATE * d_w[i];
        CLIP(v_w+i, -1, 1);
        w[i] = w[i] + v_w[i];
    }
}


static void gradient_descent_a(void *argv)
{
    alexnet *net = (alexnet *)argv;
    if (net->trainable.fc1)
    momentum_sgd(net->fc1.weights, v_fc1_weights, net->fc1.d_weights, FC_INPUT_UNITS * FC_OUTPUT_UNITS);
}

static void gradient_descent_d(void *argv)
{
    alexnet *net = (alexnet *)argv;
    if (net->trainable.fc1)
    momentum_sgd(net->fc1.bias,     v_fc1_bias,     net->fc1.d_bias,   FC_OUTPUT_UNITS);
}

static void gradient_descent(alexnet *net)
{
    gradient_descent_a((void *)(net));
    gradient_descent_d((void *)(net));
}


void calloc_alexnet_d_params(alexnet *net)
{
    net->fc1.d_weights = d_fc1_weights;
    net->fc1.d_bias = d_fc1_bias;
    zero_f32(net->fc1.d_weights, net->fc1.in_units * net->fc1.out_units);
    zero_f32(net->fc1.d_bias, net->fc1.out_units);
}

void free_alexnet_d_params(alexnet *net)
{
    net->fc1.d_weights = NULL;
    net->fc1.d_bias = NULL;
}

static float mse_loss(float *delta_preds, const float *preds, const float *targets, int units, int BATCH_SIZE)
{
    /**
     * Mean Squared Error backward
     * * Input:
     * preds       [BATCH_SIZE, units]
     * targets     [BATCH_SIZE, units]
     * Output:
     * delta_preds [BATCH_SIZE, units] (per-sample gradients)
     * */
    float mse_loss_val = 0;

    for (int p = 0; p < BATCH_SIZE; p++)
    {
        for (int i = 0; i < units; i++)
        {
            int idx = p * units + i;
            
            float diff = preds[idx] - targets[idx];
            
            delta_preds[idx] = diff; 
            
            mse_loss_val += 0.5f * diff * diff;
        }
    }
    
    mse_loss_val /= (BATCH_SIZE * units);
    ALEXNET_LOG_LAYER("MSE loss computed: %f\n", mse_loss_val);
    return mse_loss_val;
}



float backward_alexnet(alexnet *net, const int *batch_Y, const float *batch_targets)
{
    /**
     * alexnet backward
     * 
     * Input:
     *      net:      our network
     *      batch_Y:  labels of images
     * Output:
     *      net
     * */
    calloc_alexnet_d_params(net);

    if (net->batchsize > ALEXNET_STATIC_MAX_BATCH) {
        printf_("Error: batchsize %d exceeds static max batch %d\n", net->batchsize, ALEXNET_STATIC_MAX_BATCH);
        exit(1);
    }

    float *curr_grad = d_fc1_output_buf;
    float *next_grad = d_grad_ping_0;
    float loss_val = 0.0f;

#if defined(SET_CEL)
    loss_val = cross_entropy_loss(curr_grad, net->fc1.output, batch_Y, net->fc1.out_units, net->batchsize);
#else
    loss_val = mse_loss(curr_grad, net->fc1.output, batch_targets, net->fc1.out_units, net->batchsize);
#endif

    net->fc1.d_input = next_grad;
    zero_f32(net->fc1.d_input, net->batchsize * net->fc1.in_units);
    net->fc1.d_output = curr_grad;
    if (net->trainable.fc1)
        fc_op_backward_full(&(net->fc1));
    else
        fc_op_backward_input_only(&(net->fc1));
    ALEXNET_LOG_LAYER(" backward (&(net->fc1)) done\n");
    gradient_descent(net);
    ALEXNET_LOG_LAYER(" backward update_params(net) done\n");
#ifdef SHOW_OP_TIME
    alexnet_timer_now(&finish);
    duration = (finish.tv_sec - start.tv_sec);
    duration += (finish.tv_nsec - start.tv_nsec) / 1000000000.0;
#endif

    // free_alexnet_d_params(net);
    return loss_val;
}


void alexnet_train(alexnet *net, int epochs)
{
    if (net->batchsize > ALEXNET_STATIC_MAX_BATCH) {
        printf_("Error: batchsize %d exceeds static max batch %d\n", net->batchsize, ALEXNET_STATIC_MAX_BATCH);
        exit(1);
    }

    net->input = train_input_buf;
    int *batch_Y = train_batch_Y_buf;
    int *preds = train_preds_buf;

    int dataset_count = FC_TOTAL_SAMPLES;
    int steps_per_epoch = dataset_count / net->batchsize;
    if (dataset_count % net->batchsize) steps_per_epoch++;
    if (steps_per_epoch <= 0) steps_per_epoch = 1;
    if (ALEXNET_MAX_STEPS > 0 && steps_per_epoch > ALEXNET_MAX_STEPS)
        steps_per_epoch = ALEXNET_MAX_STEPS;

    ALEXNET_LOG_LAYER("\n\n>>>>>>>>>>>>>>>>>>>>>>>>>>> training begin >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n");
    for (int e = 0; e < epochs; e++)
    {
        printf_(">>>>>>>>>>>>>>>>>>>> epoch %d >>>>>>>>>>>>>>>>>>>>>>\n", e + 1);
        ALEXNET_LOG_LAYER("============================= epoch %d / %d =============================\n", e+1, epochs);
        for (int b = 0; b < steps_per_epoch; b++)
        {
            float step_loss = 0.0f;
            ALEXNET_LOG_LAYER("-----------------------------step %d / %d---------------------------------\n", b+1, steps_per_epoch);

            // get_same_batch(net->batchsize, net->input, batch_Y,
            //                net->conv1.in_w, net->conv1.in_h, net->conv1.in_channels, net->fc3.out_units);
                 int sample_offset = (b * net->batchsize) % dataset_count;
                 memcpy(net->input,
                     test_inputs + sample_offset * FC_INPUT_UNITS,
                     (size_t)net->batchsize * FC_INPUT_UNITS * sizeof(float));

        #if defined(SET_CEL)
                 for (int i = 0; i < net->batchsize; i++)
                  batch_Y[i] = test_labels[sample_offset + i];
        #else
                 memcpy(mse_targets_buf,
                     test_targets + sample_offset * FC_OUTPUT_UNITS,
                     (size_t)net->batchsize * FC_OUTPUT_UNITS * sizeof(float));
                 for (int i = 0; i < net->batchsize; i++)
                  batch_Y[i] = argmax((float *)(mse_targets_buf + i * FC_OUTPUT_UNITS), FC_OUTPUT_UNITS);
        #endif

            forward_alexnet(net);

            for (int i = 0; i < net->batchsize; i++)
                preds[i] = argmax(net->output + i * net->fc1.out_units, net->fc1.out_units);

#ifdef SHOW_PREDCITION_DETAIL
            printf_("pred[ ");
            for (int i = 0; i < net->batchsize; i++)
                printf_("%d ", preds[i]);
            printf_("]  label[ ");
            for (int i = 0; i < net->batchsize; i++)
                printf_("%d ", batch_Y[i]);
            printf_("]\n");
#endif
            compute_batch_metrics(preds, batch_Y, net->batchsize);

            step_loss = backward_alexnet(net, batch_Y, mse_targets_buf);
            printf_("epoch %d step %d/%d loss: %.6f\n", e + 1, b + 1, steps_per_epoch, step_loss);
        }
        ALEXNET_LOG_LAYER("============================= epoch %d / %d end =============================\n", e+1, epochs);
    }
    ALEXNET_LOG_LAYER(">>>>>>>>>>>>>>>>>>>>>>>>>>> training end >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n\n");

    (void)batch_Y;
    (void)preds;
}

void alexnet_test(alexnet *net)
{
    if (net->batchsize > ALEXNET_STATIC_MAX_BATCH) {
        printf_("Error: batchsize %d exceeds static max batch %d\n", net->batchsize, ALEXNET_STATIC_MAX_BATCH);
        exit(1);
    }

    int *batch_Y = test_batch_Y_buf;
    int *preds   = test_preds_buf;

    // In-memory one-batch evaluation (same data source path as training).
    int steps = 1;

    printf_(">>>>>>>>>>>>>>>>>>>>>>>>>> start test pass >>>>>>>>>>>>>>>>>>>>>>>>>>>>\n\n");

    // allocate a fresh input buffer for the test pass
    float *test_input = test_input_buf;
    float *saved_input = net->input;
    net->input = test_input;

    int total_correct = 0;
    int total_seen    = 0;

    for (int b = 0; b < steps; b++)
    {
        int sample_offset = (b * net->batchsize) % FC_TOTAL_SAMPLES;
        memcpy(net->input,
               test_inputs + sample_offset * FC_INPUT_UNITS,
               (size_t)net->batchsize * FC_INPUT_UNITS * sizeof(float));
#if defined(SET_CEL)
        for (int i = 0; i < net->batchsize; i++)
            batch_Y[i] = test_labels[sample_offset + i];
#else
        memcpy(mse_targets_buf,
               test_targets + sample_offset * FC_OUTPUT_UNITS,
               (size_t)net->batchsize * FC_OUTPUT_UNITS * sizeof(float));
        for (int i = 0; i < net->batchsize; i++)
            batch_Y[i] = argmax((float *)(mse_targets_buf + i * FC_OUTPUT_UNITS), FC_OUTPUT_UNITS);
#endif

        forward_alexnet(net);
        printf_("batch %d/%d  forward done\n", b+1, steps);

        for (int i = 0; i < net->batchsize; i++)
            preds[i] = argmax(net->output + i * net->fc1.out_units, net->fc1.out_units);

        // free_forward_activations(net);   // release all layer outputs allocated by forward

#ifdef SHOW_PREDCITION_DETAIL
        printf_("pred[ ");
        for (int i = 0; i < net->batchsize; i++)
            printf_("%d ", preds[i]);
        printf_("]  label[ ");
        for (int i = 0; i < net->batchsize; i++)
            printf_("%d ", batch_Y[i]);
        printf_("]\n");
#endif

        printf_("Test batch %d/%d stats\n", b+1, steps);
        compute_batch_metrics(preds, batch_Y, net->batchsize);

        for (int i = 0; i < net->batchsize; i++)
            if (preds[i] == batch_Y[i]) total_correct++;
        total_seen += net->batchsize;
    }

    printf_("\n--- Overall test results: %d / %d correct  (accuracy %.4f) ---\n",
           total_correct, total_seen, (float)total_correct / total_seen);
    printf_(">>>>>>>>>>>>>>>>>>>>>>>>>>> test pass end >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n\n");

    (void)test_input;
    net->input = saved_input;
    (void)batch_Y;
    (void)preds;
}


void compute_batch_metrics(const int *preds, const int *labels, int batchsize)
{
    const int classes = FC_OUTPUT_UNITS;

    // Batch accuracy
    int correct = 0;
    for (int i = 0; i < batchsize; i++)
        if (preds[i] == labels[i]) correct++;
    float accuracy = (float)correct / batchsize;
    printf_("batch accuracy:  %.4f  (%d / %d correct)\n", accuracy, correct, batchsize);

    // Macro-averaged F1 score over classes present in this batch
    int true_pos[FC6_LAYER], false_pos[FC6_LAYER], false_neg[FC6_LAYER];
    memset(true_pos,  0, classes * sizeof(int));
    memset(false_pos, 0, classes * sizeof(int));
    memset(false_neg, 0, classes * sizeof(int));
    for (int i = 0; i < batchsize; i++) {
        if (preds[i] < 0 || preds[i] >= classes || labels[i] < 0 || labels[i] >= classes)
            continue;

        if (preds[i] == labels[i]) {
            true_pos[labels[i]]++;
        } else {
            false_pos[preds[i]]++;
            false_neg[labels[i]]++;
        }
    }
    float f1_sum = 0.0f;
    int   class_count = 0;
    for (int c = 0; c < classes; c++) {
        if (true_pos[c] + false_pos[c] + false_neg[c] > 0) {
            float prec = (true_pos[c] + false_pos[c] > 0)
                         ? (float)true_pos[c] / (true_pos[c] + false_pos[c]) : 0.0f;
            float rec  = (true_pos[c] + false_neg[c] > 0)
                         ? (float)true_pos[c] / (true_pos[c] + false_neg[c]) : 0.0f;
            float f1   = (prec + rec > 0.0f)
                         ? 2.0f * prec * rec / (prec + rec) : 0.0f;
            f1_sum += f1;
            class_count++;
        }
    }
    float macro_f1 = (class_count > 0) ? f1_sum / class_count : 0.0f;
    printf_("batch macro F1:  %.4f  (over %d classes)\n", macro_f1, class_count);
}
