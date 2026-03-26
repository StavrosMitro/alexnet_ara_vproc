# alexnet_ara app layout

This folder is a compatibility app package for ARA-style application Makefiles that:
- discover apps by finding `<app>/main.c`
- compile all `*.c`, `*.cpp`, and `*.S` recursively under the app folder
- require `<app>/data.S` as an explicit dependency

## Structure

- `main.c`: entrypoint (copied from `src/alexnet.c`)
- `data.S`: dataset symbols for CIFAR-10 payloads
- `src/`: AlexNet sources and headers used by this app

## Build mode macros

`main.c` defaults to inference mode if no mode macro is defined:
- `ALEXNET_MODE_INFERENCE` (default fallback)
- `ALEXNET_MODE_TRAIN`

Optional compile-time args:
- `ALEXNET_BATCHSIZE` (train mode)
- `ALEXNET_EPOCHS` (train mode)
- `ALEXNET_INFER_IDX` (inference mode)

## Notes

- `data.S` uses `.incbin` with paths under `src/`, so CIFAR payload binaries must remain in `src/`.
- This folder is self-contained and does not require include paths outside the app tree.
