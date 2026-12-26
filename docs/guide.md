# Dictate settings and commands

[Back to setup](../README.md) · [Commands](#commands) · [Local servers](#local-servers)

## When Dictate mishears you

Start with **Input Device** and make sure you've picked the microphone you're speaking into. Under **Advanced...**, choose **Input Language** if automatic detection gets short phrases wrong. The app can switch speech engines when you change languages.

You can also choose **STT Engine** under **Advanced...**. STT means speech to text.

| Engine | When to use it |
| --- | --- |
| ANE | The default. Runs Parakeet Ultra on Apple's Neural Engine through [FluidAudio](https://github.com/FluidInference/FluidAudio). Supports 25 languages. |
| Parakeet TDT v3 | Uses MLX on the GPU when the Neural Engine helper is missing. Covers the same 25 languages. |
| Qwen3-ASR | Covers 30 languages and 22 Chinese dialects, including support for Japanese, Korean and Chinese. Requires the Python extra below. |
| Whisper Large V3 Turbo | Covers 99+ languages. Try it if your language isn't covered by the other engines. |

For Qwen3-ASR, activate the Python environment you installed Dictate in. Run `python -m pip install --upgrade "dictate-mlx[qwen3-asr]"`. From a source checkout, use `python -m pip install -e ".[qwen3-asr]"`.

### Neural Engine helper

Homebrew builds `dictate-stt` for you. [Source build instructions](../CONTRIBUTING.md#build-the-speech-helper) are available if you installed with Python. The first run downloads about 600 MB for Parakeet Ultra and compiles it for your chip. If Parakeet v3 is already cached, Dictate can keep using it until you reopen the app.

The helper stays running between recordings. Dictate gives it the path to a temporary WAV file and reads the transcript from its output. Speech recognition finishes before cleanup starts. The [September benchmarks](audit-september2026.md) measured an older build.

## When Dictate changes your wording

Choose **Writing Style** in the waveform menu.

- **Clean Up** adjusts punctuation and capitalization. Short, clean phrases of up to eight words can skip the model.
- **Raw** skips rewriting. Use it for prompts, code snippets or a phrase you want to check against the speech engine.
- **Professional**, **Email**, **Slack/Chat** and **Tweet** change the tone or format. Review the text before sending it.
- **Bullet Points** turns a spoken list into bullets. **Technical** asks for more precise wording.

To translate, turn on **LLM Cleanup**, choose **Clean Up**, then pick **Output Language** under **Advanced...**. Choose **Same as input** to stop translating. The check that catches a model answering a dictated question applies to **Clean Up** without translation.

### Choose a cleanup model

| Quality setting | Approximate download | What to expect |
| --- | --- | --- |
| Fast (1.5B) | 950 MB | Qwen2.5 uses the least memory. It may change more of your wording. |
| Balanced (2B) | 1.8 GB | Qwen3.5 is the usual starting point on most Macs. |
| Quality (4B) | 3.1 GB | The larger Qwen3.5 model is the default on Max and Ultra chips. |
| API Server | No bundled cleanup model | Uses a server you already run on this Mac. |

Dictate downloads the selected model and caches it. Open **Advanced...** and choose **Manage Models** to inspect downloads. The default Hugging Face cache is `~/.cache/huggingface/`.

## Local servers

Use this only if you already run a model server. It needs to accept OpenAI-compatible requests at `/v1/chat/completions`. For a server that uses its loaded model when asked for `default`, run the following.

```bash
dictate config set llm_endpoint localhost:1234
dictate config set api_model default
dictate config set quality api
```

For Ollama, run `ollama list` and use the exact name of a local chat model you have installed. For example, if the list includes `qwen2.5:3b`, run these commands.

```bash
dictate config set llm_endpoint localhost:11434
dictate config set api_model qwen2.5:3b
dictate config set quality api
```

Quit and reopen Dictate after changing settings in Terminal. In the menu, choose **Quality** then **API Server**. The address is under **Advanced...** in **LLM Endpoint**.

This source version accepts `localhost`, `127.0.0.1` and `[::1]`. It blocks model names containing `cloud`, including local models with that word in their names. A name can't tell Dictate whether a server forwards requests. If you're unsure, run `dictate config set quality balanced` and reopen Dictate.

## Commands

Run `dictate` to start the menu bar app. Run `dictate --help` for all commands.

| Command | What it does |
| --- | --- |
| `dictate -V` | Show the installed version |
| `dictate status` | Check your setup and models |
| `dictate doctor` | Check permissions, devices and model availability |
| `dictate devices` | List input devices and their numbers |
| `dictate stats` | Show usage totals |
| `dictate config` | Show preferences |
| `dictate config reset` | Restore defaults |
| `dictate update --check` | Check for a newer release |
| `dictate update` | Install an update |
| `dictate --foreground` | Keep Dictate in Terminal to see logs |

### Change a setting

Run `dictate config set ptt_key cmd_r` to use Right Command. Replace `ptt_key` and `cmd_r` with a key and value from the table. Restart Dictate to apply Terminal changes.

| Key | Values |
| --- | --- |
| `writing_style` | clean, professional, bullets, email, slack, technical, tweet, raw |
| `quality` | api, fast, balanced, quality |
| `stt` | ane, qwen3-asr, parakeet, whisper |
| `input_language`, `output_language` | auto, en, pl, de, fr, es, it, pt, nl, ja, zh, ko, ru |
| `ptt_key` | ctrl_l, ctrl_r, cmd_r, alt_l, alt_r |
| `command_key` | none, alt_r, alt_l, cmd_r, ctrl_r |
| `llm_cleanup`, `advanced_mode` | on, off |
| `sound` | 0 (Soft Pop), 1 (Chime), 2 (Warm Harmonic), 3 (Subtle Click), 4 (Marimba), 5 (Simple Beep), 6 (None) |
| `llm_endpoint` | A local address such as localhost:11434 |
| `api_model` | The name of a local model or default |
| `device_id` | A number from `dictate devices` or auto |

For Bash, source [dictate.bash](../completions/dictate.bash) from your `~/.bashrc`. For Zsh, copy [dictate.zsh](../completions/dictate.zsh) to a directory in `$fpath` as `_dictate`, then run `autoload -Uz compinit && compinit`.

The background log is at `~/Library/Logs/Dictate/dictate.log`. Review any excerpt for personal information before sharing it.
