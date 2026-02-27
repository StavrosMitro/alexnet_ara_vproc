# ------------------------------------------------------------------------------
# Toolchain Setup (Matching the Ara LLVM flow)
# ------------------------------------------------------------------------------
# If LLVM_INSTALL_DIR is not set in your environment, it will use standard clang
LLVM_INSTALL_DIR ?= /usr
RISCV_CC = $(LLVM_INSTALL_DIR)/bin/clang
RISCV_OBJDUMP = $(LLVM_INSTALL_DIR)/bin/llvm-objdump
RISCV_STRIP = $(LLVM_INSTALL_DIR)/bin/llvm-strip

# ------------------------------------------------------------------------------
# Architecture and Flags
# ------------------------------------------------------------------------------
# Clang requires the --target flag for cross-compilation
TARGET_TRIPLE = --target=riscv64-unknown-elf
ARCH_FLAGS = -march=rv64gcv -mabi=lp64d

# Optimization flags for Clang to encourage RVV auto-vectorization
OPT_FLAGS = -O3 -fno-vectorize -mllvm --riscv-v-vector-bits-min=128

CFLAGS = -w -g $(TARGET_TRIPLE) $(ARCH_FLAGS) $(OPT_FLAGS)
LDFLAGS = -lm -lpthread

# ------------------------------------------------------------------------------
# Directories and Files
# ------------------------------------------------------------------------------
TARGET = alexnet
OBJDIR = ./obj/
SRC = ./src/

LAYER_OBJ = activation_layer.o batchnorm_layer.o convolution_layer.o dropout_layer.o maxpooling_layer.o fc_layer.o
LAYER_OBJS = $(addprefix $(OBJDIR), $(LAYER_OBJ))

TAR_OBJ = train.o inference.o data.o matrix.o
TAR_OBJS = $(addprefix $(OBJDIR), $(TAR_OBJ))

# ------------------------------------------------------------------------------
# Build Rules
# ------------------------------------------------------------------------------
all: $(TARGET)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(OBJDIR)%.o: $(SRC)%.c | $(OBJDIR)
	$(RISCV_CC) $(CFLAGS) -c $< -o $@

$(TARGET): $(TAR_OBJS) $(LAYER_OBJS) $(SRC)alexnet.c
	$(RISCV_CC) $(CFLAGS) $(SRC)alexnet.c $(TAR_OBJS) $(LAYER_OBJS) -o $@ $(LDFLAGS)
	# Matching the Ara Makefile's post-compilation flow: Dump and Strip
	$(RISCV_OBJDUMP) -d $@ > $@.dump
	$(RISCV_STRIP) $@ -S --strip-unneeded

clean: 
	rm -rf $(OBJDIR) $(TARGET) $(TARGET).dump