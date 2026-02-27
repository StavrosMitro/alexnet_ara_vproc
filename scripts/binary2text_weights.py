import numpy as np

# --- 1. Network Dimensions ---
IN_CHANNELS = 3
C1_CHANNELS, C1_KERNEL = 64,  3
C2_CHANNELS, C2_KERNEL = 128, 3
C3_CHANNELS, C3_KERNEL = 256, 3
C4_CHANNELS, C4_KERNEL = 256, 3
C5_CHANNELS, C5_KERNEL = 128, 3

POOLING5_L = 4
FC1_IN = C5_CHANNELS * POOLING5_L * POOLING5_L  # 128 * 4 * 4 = 2048

FC6_LAYER = 512
FC7_LAYER = 512
OUT_LAYER = 10

# --- 2. Define the EXACT order of fwrite() calls in save_alexnet ---
# sequence: conv1-5 -> fc1-3 -> bn1-5
read_sequence = [
    # Convolutions
    {"name": "conv1", "type": "conv", "in": IN_CHANNELS, "out": C1_CHANNELS, "k": C1_KERNEL},
    {"name": "conv2", "type": "conv", "in": C1_CHANNELS, "out": C2_CHANNELS, "k": C2_KERNEL},
    {"name": "conv3", "type": "conv", "in": C2_CHANNELS, "out": C3_CHANNELS, "k": C3_KERNEL},
    {"name": "conv4", "type": "conv", "in": C3_CHANNELS, "out": C4_CHANNELS, "k": C4_KERNEL},
    {"name": "conv5", "type": "conv", "in": C4_CHANNELS, "out": C5_CHANNELS, "k": C5_KERNEL},
    
    # Fully Connected
    {"name": "fc1",   "type": "fc",   "in": FC1_IN,      "out": FC6_LAYER},
    {"name": "fc2",   "type": "fc",   "in": FC6_LAYER,   "out": FC7_LAYER},
    {"name": "fc3",   "type": "fc",   "in": FC7_LAYER,   "out": OUT_LAYER},
    
    # Batch Normalizations (units = out_channels of corresponding conv)
    {"name": "bn1",   "type": "bn",   "units": C1_CHANNELS},
    {"name": "bn2",   "type": "bn",   "units": C2_CHANNELS},
    {"name": "bn3",   "type": "bn",   "units": C3_CHANNELS},
    {"name": "bn4",   "type": "bn",   "units": C4_CHANNELS},
    {"name": "bn5",   "type": "bn",   "units": C5_CHANNELS},
]

# --- 3. Read the binary file ---
print("Reading weights.bin...")
try:
    all_data = np.fromfile('temp.weights', dtype=np.float32)
except FileNotFoundError:
    print("Error: weights.bin not found!")
    exit(1)

# --- 4. Process and Generate C Code ---
output_file = 'weights.c'
print(f"Generating {output_file}...")

with open(output_file, 'w') as f:
    f.write('#include "network.h"\n\n')
    f.write('#ifdef INFERENCE_MODE\n\n')
    
    current_index = 0
    
    # Pass 1: Write INFERENCE CONST Arrays
    for layer in read_sequence:
        f.write(f'// --- {layer["name"].upper()} ---\n')
        
        if layer["type"] == "conv":
            num_w = layer["out"] * layer["in"] * layer["k"] * layer["k"]
            num_b = layer["out"]
            
            w_data = all_data[current_index : current_index + num_w]
            current_index += num_w
            
            b_data = all_data[current_index : current_index + num_b]
            current_index += num_b
            
            f.write(f'const float {layer["name"]}_weights[{num_w}] = {{ {", ".join([f"{w:.9g}f" for w in w_data])} }};\n')
            f.write(f'const float {layer["name"]}_bias[{num_b}] = {{ {", ".join([f"{b:.9g}f" for b in b_data])} }};\n\n')
            
        elif layer["type"] == "fc":
            num_w = layer["out"] * layer["in"]
            num_b = layer["out"]
            
            w_data = all_data[current_index : current_index + num_w]
            current_index += num_w
            
            b_data = all_data[current_index : current_index + num_b]
            current_index += num_b
            
            f.write(f'const float {layer["name"]}_weights[{num_w}] = {{ {", ".join([f"{w:.9g}f" for w in w_data])} }};\n')
            f.write(f'const float {layer["name"]}_bias[{num_b}] = {{ {", ".join([f"{b:.9g}f" for b in b_data])} }};\n\n')
            
        elif layer["type"] == "bn":
            # Assuming save_batchnorm_weights writes gamma, beta, mean, and variance
            # Change this if your C code saves them differently!
            units = layer["units"]
            
            gamma_data = all_data[current_index : current_index + units]; current_index += units
            beta_data  = all_data[current_index : current_index + units]; current_index += units
            mean_data  = all_data[current_index : current_index + units]; current_index += units
            var_data   = all_data[current_index : current_index + units]; current_index += units
            
            f.write(f'const float {layer["name"]}_gamma[{units}] = {{ {", ".join([f"{v:.9g}f" for v in gamma_data])} }};\n')
            f.write(f'const float {layer["name"]}_beta[{units}] = {{ {", ".join([f"{v:.9g}f" for v in beta_data])} }};\n')
            f.write(f'const float {layer["name"]}_mean[{units}] = {{ {", ".join([f"{v:.9g}f" for v in mean_data])} }};\n')
            f.write(f'const float {layer["name"]}_var[{units}] = {{ {", ".join([f"{v:.9g}f" for v in var_data])} }};\n\n')

    f.write('#else // TRAINING MODE\n\n')
    
    # Pass 2: Write TRAINING Mutable Arrays
    for layer in read_sequence:
        if layer["type"] == "conv":
            num_w = layer["out"] * layer["in"] * layer["k"] * layer["k"]
            f.write(f'float {layer["name"]}_weights[{num_w}];\n')
            f.write(f'float {layer["name"]}_bias[{layer["out"]}];\n')
        elif layer["type"] == "fc":
            num_w = layer["out"] * layer["in"]
            f.write(f'float {layer["name"]}_weights[{num_w}];\n')
            f.write(f'float {layer["name"]}_bias[{layer["out"]}];\n')
        elif layer["type"] == "bn":
            f.write(f'float {layer["name"]}_gamma[{layer["units"]}];\n')
            f.write(f'float {layer["name"]}_beta[{layer["units"]}];\n')
            f.write(f'float {layer["name"]}_mean[{layer["units"]}];\n')
            f.write(f'float {layer["name"]}_var[{layer["units"]}];\n')
            
    f.write('\n#endif\n')

print(f"\nSuccess! Read {current_index} total floats.")

if current_index != len(all_data):
    print(f"\n[!] WARNING: Mismatch detected.")
    print(f"    Expected to read {current_index} floats based on dimensions.")
    print(f"    File actually contains {len(all_data)} floats.")
    print("    Check your save_batchnorm_weights C function to ensure it saves exactly 4 arrays (gamma, beta, mean, var) per BN layer.")