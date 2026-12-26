# Timing a short dictation

On an Apple M5 Max, I used one 4.237-second English recording for each run. The input was a 16 kHz mono WAV made with the macOS `say` command. All three settings returned the same words as the example in the [README](../README.md#how-fast-is-it).

The clock started with a WAV file already on disk. It stopped when the Swift helper returned text, or when `TextCleaner.cleanup` returned for the two cleanup runs. The test used a persistent `dictate-stt serve --model-version v3` process, one warm-up per setting and ten measured requests. Times include sending the file path to the helper and reading its response.

| Setting | Ten runs in milliseconds | Median |
| --- | --- | ---: |
| Parakeet v3 | 39.8, 39.6, 41.2, 40.5, 40.4, 40.1, 39.7, 39.9, 40.0, 42.1 | 40.05 |
| Parakeet v3 plus Qwen2.5 1.5B 4-bit | 170.3, 175.0, 164.5, 163.5, 161.8, 178.2, 169.7, 165.8, 172.3, 180.2 | 170.0 |
| Parakeet v3 plus Qwen3.5 2B 4-bit | 226.5, 220.0, 226.5, 230.3, 247.2, 221.4, 229.1, 237.0, 229.8, 214.2 | 227.8 |

The startup download, model loading, microphone capture, writing the WAV, menu bar processing and paste are outside the timing window. The default helper can also use Parakeet Ultra. This test only measured v3. A single synthetic voice tells us little about accents, noisy rooms or long recordings.

## Make the same input

From a checkout with the [helper built](../CONTRIBUTING.md#build-the-speech-helper), run the following in a fresh temporary directory or use unique filenames.

```bash
say -o sample.aiff "Can you move the meeting to Friday? I'll bring my laptop and the microphone."
afconvert -f WAVE -d LEI16@16000 -c 1 sample.aiff sample.wav
```

Pass the absolute path to `dictate-stt serve --model-version v3` as one JSON line per request, for example `{"path":"/tmp/sample.wav"}`. Wait for `{"ready":true}` before starting the timer. The helper's own `duration_ms` measures a narrower interval. Use a monotonic timer around the request and response to compare with the table.

## Memory

I ran the sample sentence above through `TranscriptionPipeline` on an M5 Max. Each setting ran once in a fresh Python process with cached models and `HF_HUB_OFFLINE=1`. I called `preload_models()` and then `process()` with the 16 kHz samples. All three runs returned the same sentence.

| MLX Parakeet v3 with | Peak memory footprint in bytes |
| --- | ---: |
| Cleanup disabled | 2,647,099,768 |
| Qwen2.5 1.5B 4-bit | 4,050,537,952 |
| Qwen3.5 2B 4-bit | 4,320,972,592 |

I used the **peak memory footprint** reported by macOS `/usr/bin/time -l`, including model loading. The README rounds to decimal GB. This measures the Python process with speech and cleanup in the same process. It excludes the menu, microphone capture, other apps and the operating system. The Swift helper runs separately, so the speed results above use a different setup. Longer recordings and different models can change memory use.

## Input language

I used the same 4.24-second English clip on the M5 Max. I warmed each setting once, then timed ten calls per setting to each transcriber, alternating which setting ran first. Both settings produced the same words. These medians cover recognition only, with audio already in memory.

| Speech engine | Auto-detect | English |
| --- | ---: | ---: |
| Whisper Large V3 Turbo on MLX | 211.9 ms | 121.3 ms |
| Parakeet v3 on MLX | 48.7 ms | 50.4 ms |

Whisper can skip language detection when you tell it what to expect. Parakeet uses the same recognition path either way. The small difference between its two runs is timing variation. To repeat the Whisper test in the app, choose the input language first, then check **Advanced...** and **STT Engine**. Changing the language can switch the engine.
