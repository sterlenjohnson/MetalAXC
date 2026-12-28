# Contributing

Thanks for looking. MetalAXC is built for one machine, the 16-inch 2019 MacBook Pro with a
Radeon Pro 5600M and 16 GB of RAM, and that is the only tested setup.

## Share your performance

If you have another Intel Mac with an AMD graphics card, please add your results and share your
performance. Open an issue with the **Performance report** template. Without a discrete AMD GPU
MetalAXC stops with a message.

`python3 tools/serve.py MODEL.gguf --log speed.jsonl` writes one line for each request, with
reading (`pp`) and writing (`tg`) speed in tokens per second.

## Before you start

- Questions and ideas go in [Discussions](https://github.com/sterlenjohnson/MetalAXC/discussions).
- Bugs go in an issue.
- For a large change, please open an issue first.

## Build and test

```sh
make
make test     # no GPU or model needed
```

If you changed kernels, a backend or model code, also run these with nothing else using the GPU:

```sh
make test-accuracy MODEL=path/to/model.gguf   # Qwen4 UD-IQ2_XS, or a model listed in tests/ref
make test-model MODEL=path/to/model.gguf      # the model behind the server
```

The [Tests section of the README](README.md#tests) lists the tests for single parts.

## Speed changes

The Mac slows down when it is hot, so one run proves little. `python3 tools/abbench.py`
compares two builds or settings in A B B A order from cool (it needs `pgctl`). Give the
numbers before and after, the model file, and whether the Mac was cool.

## Pull requests

- Keep one change to a pull request, and add no new compiler warnings.
- If you copy or adapt code, keep its copyright notice and add it to
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Don't commit model files.
- Your contribution is under the [MIT license](LICENSE).
