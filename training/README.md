# Training

These are the scripts that made the released models, kept as they ran on one 24 GB+ NVIDIA GPU. Run them from the root of this repo with `torch`, `transformers`, `soundfile`, `librosa`, `pandas`, `pyarrow`, `kokoro`, `gguf` and `safetensors` installed. The data named in the main README goes under `data/`.

## Cleanup

1. `write.py 660` has a local model write dictation as it was said and as it was meant. It expects an OpenAI-compatible server on port 18300.
2. `label.py` transcribes the clean training speech with the original speech model.
3. `prep.py` turns it all into words marked keep or delete.
4. `train.py microsoft/deberta-v3-large runs/teacher 3 12 2e-5` trains the teacher, and `soft.py runs/teacher prep/soft.jsonl` collects its opinions.
5. `base.py`, then `train.py runs/electra-base runs/base 5 32 5e-5 --teach prep/soft.jsonl` trains the small model.
6. `export.py runs/base cleanup.bin` writes the file `dictation-clean` reads.

## Speech

1. `speak.py` makes speech with many numbers in it, so the tuned model keeps writing digits.
2. `noiseft.py 1500 runs/speech 4e-6` tunes the model for 25 minutes on speech mixed with other voices and noise.
3. `blend.py original.safetensors runs/speech/model.safetensors 0.6 blended.safetensors` averages it with the original.
4. `swap.py` puts the weights into the BF16 GGUF from [handy-computer/cohere-transcribe-2.0-nano-gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf). `transcribe-quantize` from transcribe.cpp then makes a Q4_K_M and a Q6_K version, and `mix.py` combines the two into one that Voxtype can read.
5. `npu.py original speech.safetensors speech-npu.xml` turns the encoder into the network Intel NPUs run. It also needs `openvino` and `nncf`.
