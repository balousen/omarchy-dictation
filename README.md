# Omarchy Dictation

Turns speech into clean text on your own machine, without a GPU: one small program, `dictate`, and two small models.

- `speech.gguf` (348 MB) is Cohere Transcribe 2.0 Nano, tuned to keep to the speaker when other people are talking. The tuned weights are averaged with the original (60/40) and quantized to 4 bits, with the tensors Voxtype can't read at 5 bits kept at 6. Voxtype 1.4.3 and later can run it too.
- `cleanup.bin` (110 MB) is an 8-bit ELECTRA-base that marks each word keep or delete. It takes out "um"s, repeats and false starts, and can't add or change a word. **It only knows English and deletes real words in other languages.** 
Both are attached to each [release](https://github.com/omacom/omarchy-dictation/releases).

## Dictating

```bash
dictate start wtype --   # records in the background
dictate stop             # runs: wtype -- "What you said."
```

`dictate toggle COMMAND...` does either, `dictate cancel` throws the recording away and `dictate status` says whether it is recording. The command gets the text as its last argument, so what happens to it is up to you.

There is no background service. The models load while you speak, and the program is gone once the text is delivered. Long dictations are transcribed at pauses along the way, so the wait at the end stays short. Silence types nothing.

| Variable | |
| --- | --- |
| `DICTATE_LIVE=1` | Run the command at every pause instead of once at the end. It gets more words wrong (6.7% instead of 6.2%), because it can't take back what it already typed when you correct yourself. |
| `DICTATE_LANGUAGE=de` | Speak another language: `fr` `de` `it` `es` `pt` `el` `nl` `pl` `zh` `ja` `ko` `vi` `ar`. Only English is cleaned up. |
| `DICTATE_MODELS=dir` | Where `speech.gguf` and `cleanup.bin` are, instead of `/usr/share/omarchy-dictation`. |

## Building

It needs PipeWire, PCRE2, a C compiler with OpenMP, and [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) 0.6.0 built with `-DTRANSCRIBE_BUILD_SHARED=ON -DTRANSCRIBE_GGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF`, which picks the fastest code for the processor when it starts.

```bash
make
make test CLEANUP=cleanup.bin
```

## Only the cleanup

`dictation-clean` reads text and prints it cleaned up, with numbers, times, money and addresses written the way people type them. Other dictation programs can run it on their transcripts, as [Voxtype](https://voxtype.io) does with `[output.post_process]`. For any language but English, leave it out.

```bash
echo "Um, I think we should meet at four thirty p.m. on Tuesday." | ./dictation-clean cleanup.bin
# I think we should meet at 4:30 PM on Tuesday.
```

## Results

Share of words wrong after both steps, on English clips kept out of training:

| Clips | Words wrong |
| --- | --- |
| Real people talking (351) | 4.1% |
| Clean dictation (115) | 1.2% |
| Dictation with "um"s and corrections (103) | 6.5% |
| Other people talking in the background (50) | 9.3% |
| Noise (50) | 3.0% |

Most of the dictation clips are read by a synthetic voice from the same family (Kokoro) as some of the training speech, though not by the same voices. We had seen about 25 of the test sentences before finishing.

A 50-clip check took a median 0.07 s per clip for speech on an AMD laptop's CPU and 0.13 s on an Intel Core Ultra X7 358H.

On 40 recordings each of German, Spanish, French and Japanese, the tuned speech model was as accurate as the original to within 0.1 points, or better.

Speech models misspell "Omarchy", so `src/names.c` corrects what they write instead. Of 324 synthetic sentences saying it in 27 voices and three pronunciations, 316 came out right; without it, 4 did.

## Training data

- Speech: [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr) (CC BY 4.0), [DisfluencySpeech](https://huggingface.co/datasets/amaai-lab/DisfluencySpeech) (Apache 2.0) and speech made with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0). The labels are what the original model writes for the clean recording.
- Cleanup: DisfluencySpeech, [halo-dictation-cleanup-data](https://huggingface.co/datasets/hemlo231/halo-dictation-cleanup-data) (Apache 2.0), the rows of [dictation-disfluency-english](https://huggingface.co/datasets/addyo07/dictation-disfluency-english) marked Apache 2.0, CC0, public domain or synthetic, and sentences written by Qwen4. A larger DeBERTa-v3 model trained on the same data was its teacher. The scripts are in [training](training).

## License

The code is [MIT](LICENSE). The models are [Apache 2.0](LICENSE-models), as are the ones they were made from.
