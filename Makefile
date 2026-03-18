# ------------------------------------------------------------------------------
# Toolchain Setup (Matching the Ara LLVM flow)
# ------------------------------------------------------------------------------
LLVM_INSTALL_DIR = /home/stavros/ara/install/riscv-llvm
RISCV_CC = $(LLVM_INSTALL_DIR)/bin/clang
RISCV_OBJDUMP = $(LLVM_INSTALL_DIR)/bin/llvm-objdump
RISCV_STRIP = $(LLVM_INSTALL_DIR)/bin/llvm-strip

RISCV_SYSROOT = /home/stavros/ara/install/riscv-llvm/riscv64-unknown-elf

# ------------------------------------------------------------------------------
# Architecture and Flags
# ------------------------------------------------------------------------------
TARGET_TRIPLE = --target=riscv64-unknown-elf
ARCH_FLAGS = -march=rv64gcv -mabi=lp64d

# Optimization flags for Clang
OPT_FLAGS = -O3 -fno-vectorize -mllvm --riscv-v-vector-bits-min=128

CFLAGS = -w -g $(TARGET_TRIPLE) --sysroot=$(RISCV_SYSROOT) $(ARCH_FLAGS) $(OPT_FLAGS)
LDFLAGS = -lm -fuse-ld=lld

# ------------------------------------------------------------------------------
# Directories and Files
# ------------------------------------------------------------------------------
TARGET = alexnet
OBJDIR = ./obj/
SRC = ./src/

LAYER_OBJ = activation_layer.o batchnorm_layer.o convolution_layer.o dropout_layer.o maxpooling_layer.o fc_layer.o
LAYER_OBJS = $(addprefix $(OBJDIR), $(LAYER_OBJ))

# TAR_OBJ: Αντικαταστήσαμε το cifar10_dataset.o με το dataset_bin.o
TAR_OBJ = train.o inference.o data.o matrix.o weights.o image_inference.o dataset_bin.o
TAR_OBJS = $(addprefix $(OBJDIR), $(TAR_OBJ))

# ------------------------------------------------------------------------------
# Build Rules
# ------------------------------------------------------------------------------
all: $(TARGET)

$(OBJDIR):
	mkdir -p $(OBJDIR)

# Κανόνας για τα αρχεία C
$(OBJDIR)%.o: $(SRC)%.c | $(OBJDIR)
	$(RISCV_CC) $(CFLAGS) -c $< -o $@

# Ειδικός κανόνας για το data.S (το ονομάζουμε dataset_bin.o για να μην μπερδευτεί με το data.c)
$(OBJDIR)dataset_bin.o: $(SRC)data.S | $(OBJDIR)
	$(RISCV_CC) $(CFLAGS) -c $< -o $@

$(TARGET): $(TAR_OBJS) $(LAYER_OBJS) $(SRC)alexnet.c
	$(RISCV_CC) $(CFLAGS) $(SRC)alexnet.c $(TAR_OBJS) $(LAYER_OBJS) -o $@ $(LDFLAGS)
	$(RISCV_OBJDUMP) -d $@ > $@.dump
	$(RISCV_STRIP) $@ -S --strip-unneeded

clean: 
	rm -rf $(OBJDIR) $(TARGET) $(TARGET).dump