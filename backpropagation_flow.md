# AlexNet Backpropagation Flow (This Codebase)

This document describes the exact backward-pass flow implemented in `src/train.c` (`backward_alexnet`) and the math used in each layer implementation.

## 1) End-to-end backward flow

```mermaid
flowchart TD
  A["Forward output logits: fc3.output"] --> B["Cross-Entropy gradient init: dL/dz = softmax(z) - one_hot(y)"]
  B --> C["fc3 backward"]
  C --> D["relu7 backward"]
  D --> E["fc2 backward"]
  E --> F["relu6 backward"]
  F --> G["fc1 backward"]
  G --> H["maxpool5 backward"]
  H --> I["relu5 backward"]
  I --> J["batchnorm5 backward"]
  J --> K["conv5 backward"]
  K --> L["relu4 backward"]
  L --> M["batchnorm4 backward"]
  M --> N["conv4 backward"]
  N --> O["relu3 backward"]
  O --> P["batchnorm3 backward"]
  P --> Q["conv3 backward"]
  Q --> R["maxpool2 backward"]
  R --> S["relu2 backward"]
  S --> T["batchnorm2 backward"]
  T --> U["conv2 backward"]
  U --> V["maxpool1 backward"]
  V --> W["relu1 backward"]
  W --> X["batchnorm1 backward"]
  X --> Y["conv1 backward"]
  Y --> Z["Momentum SGD update on all trainable params"]
```

Reference implementation entrypoint: `backward_alexnet` in `src/train.c`.

## 2) Analytical description per stage

Notation:
- `B`: batch size
- `x`: layer input
- `y`: layer output
- `d_output = dL/dy`
- `d_input = dL/dx`

### A. Loss gradient initialization (logits -> fc3.d_output)

Implemented in `cross_entropy_loss` (`src/train.c:23`).

For each sample `p` and class `i`:
- `s_i = exp(z_i - max(z)) / sum_j exp(z_j - max(z))`
- `dL/dz_i = s_i - 1{i = y_true}`

This is the standard softmax + cross-entropy combined gradient.

Analytical form for one sample `p`:
- Logits: `z_p in R^K`
- Softmax: `s_{p,i} = exp(z_{p,i}) / sum_j exp(z_{p,j})`
- One-hot target: `y_{p,i}`
- Loss: `L_p = -sum_i y_{p,i} log(s_{p,i})`
- Gradient wrt logits: `dL_p/dz_{p,i} = s_{p,i} - y_{p,i}`

Mini-batch objective:
- `L = (1/B) * sum_{p=1..B} L_p`

### B. Fully connected backward (`fc_op_backward`)

Implemented in `src/fc_layer.c:84`.

Forward form:
- `y = xW + b`, with `W` laid out as `[in_units, out_units]`.

Backward:
- `d_input = d_output * W^T`
- `dW = (x^T * d_output) / B`
- `db = sum_p d_output[p, :] / B`

Code explicitly averages `dW` and `db` by batch size.

Matrix form (`X in R^{B x I}`, `W in R^{I x O}`, `D = dL/dY in R^{B x O}`):
- `Y = XW + 1b^T`
- `dL/dX = D W^T`
- `dL/dW = (X^T D) / B`
- `dL/db = (sum_rows D) / B`

### C. ReLU backward (`relu_op_backward`)

Implemented in `src/activation_layer.c:52`.

Elementwise:
- `d_input = d_output * 1{x > 0}`

Equivalent derivative:
- If `x <= 0`, `dL/dx = 0`
- If `x > 0`, `dL/dx = dL/dy`

### D. MaxPool backward (`max_pooling_op_backward`)

Implemented in `src/maxpooling_layer.c:80`.

For each pooling window:
- Find argmax position from forward input window.
- Route upstream gradient only to that argmax index.
- Others get zero.

In code: `op->d_input[in_shift] += op->d_output[out_shift]`.

Analytical routing rule on a pooling region `R`:
- `y = max_{u in R} x_u`
- `dL/dx_u = dL/dy` if `u = argmax_{v in R} x_v`, else `0`

### E. BatchNorm backward (`batch_norm_op_backward`)

Implemented in `src/batchnorm_layer.c:91`.

Per channel `c` (with `M = B * spatial_size`):
- `d_gamma[c] = (1/B) * sum_{n,s} x_norm[n,c,s] * d_output[n,c,s]`
- `d_beta[c]  = (1/B) * sum_{n,s} d_output[n,c,s]`
- `dxnorm = d_output * gamma[c]`
- `S1[c] = sum_{n,s} dxnorm[n,c,s]`
- `S2[c] = sum_{n,s} dxnorm[n,c,s] * x_norm[n,c,s]`
- `d_input = inv_std * (dxnorm - (S1 + x_norm*S2)/M)`

Where `inv_std = 1 / sqrt(var[c] + EPSILON)`.

Forward equations (per channel `c`):
- `mu_c = (1/M) * sum_t x_t`
- `var_c = (1/M) * sum_t (x_t - mu_c)^2`
- `xhat_t = (x_t - mu_c) / sqrt(var_c + eps)`
- `y_t = gamma_c * xhat_t + beta_c`

Backward compact form used by the code:
- `dxhat_t = d_output_t * gamma_c`
- `S1_c = sum_t dxhat_t`
- `S2_c = sum_t dxhat_t * xhat_t`
- `d_input_t = inv_std_c * (dxhat_t - (S1_c + xhat_t*S2_c)/M)`

### F. Convolution backward (`conv_op_backward`)

Implemented in `src/convolution_layer.c:194`.

The code uses `img2col/col2img` + GEMM.

Gradients:
- Weight gradient accumulates over batch via matrix multiply with per-sample `d_output` and sample `input_col`.
- Bias gradient is channel-wise sum over output spatial positions, then averaged by batch.
- Input gradient uses transposed filters:
  - reshape/transpose `d_output`
  - multiply with `W^T`
  - map back by `col2img`.

Conceptually:
- `dW = sum_p (im2col(x_p)^T * dY_p) / B`
- `db = sum_{p,h,w} dY_p[:,h,w] / B`
- `dX_p = col2img(dY_p * W^T)`

Expanded index form (single sample):
- `y_{c_o,h,w} = sum_{c_i,u,v} W_{c_o,c_i,u,v} * x_{c_i,h+u,w+v} + b_{c_o}`
- `dW_{c_o,c_i,u,v} = sum_{h,w} dY_{c_o,h,w} * x_{c_i,h+u,w+v}`
- `db_{c_o} = sum_{h,w} dY_{c_o,h,w}`
- `dX_{c_i,h,w} = sum_{c_o,u,v} dY_{c_o,h-u,w-v} * W_{c_o,c_i,u,v}`

In this implementation, `im2col + GEMM` computes these sums efficiently.

## 3) Analytical training mathematics (full step)

For one mini-batch:
1. Forward pass computes logits `z` and batch loss `L`.
2. Initialize top gradient: `dZ = softmax(z) - Y_onehot`.
3. Backpropagate by chain rule through all layers in reverse order:
  - If `a = f(b)`, then `dL/db = dL/da * da/db`.
4. Aggregate parameter gradients for each trainable tensor `theta`.
5. Update parameters with momentum SGD.

Momentum SGD in `src/train.c` (`momentum_sgd`):
- Velocity: `v_t = 0.9 * v_{t-1} - lr * g_t`
- Clip: `v_t = clip(v_t, -1, 1)`
- Parameter update: `theta_t = theta_{t-1} + v_t`

Where:
- `g_t` is gradient from current mini-batch (`d_weights`, `d_bias`, `d_gamma`, `d_beta`).
- `lr = 0.01` in current code.

Equivalent optimization objective:
- `min_theta E_{(x,y)~data}[ CE(y, f_theta(x)) ]`

with stochastic mini-batch approximation:
- `g_t ~= (1/B) * sum_{p=1..B} grad_theta L_p(theta)`.

## 4) Important implementation notes

- Dropout is applied only in forward (`src/alexnet.c:323`, `src/alexnet.c:342`) and there is no explicit dropout backward mask in the current code.
- Parameter update happens after all backward ops via momentum SGD (`src/train.c:95`, `src/train.c:168`, `src/train.c:578`).
- The backward path follows strict reverse order of forward dependencies.

## 5) Compact backward sequence (one line)

`CE grad -> fc3 -> relu7 -> fc2 -> relu6 -> fc1 -> mp5 -> relu5 -> bn5 -> conv5 -> relu4 -> bn4 -> conv4 -> relu3 -> bn3 -> conv3 -> mp2 -> relu2 -> bn2 -> conv2 -> mp1 -> relu1 -> bn1 -> conv1 -> SGD`
