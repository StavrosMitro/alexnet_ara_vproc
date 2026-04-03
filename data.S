.section .rodata

.global test_inputs
.align 4
test_inputs:
    .incbin "generated_data/inputs_data.bin"

.global test_labels
.align 4
test_labels:
    .incbin "generated_data/labels_data.bin"