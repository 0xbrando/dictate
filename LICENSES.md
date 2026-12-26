# Dependency Licenses

See [pyproject.toml](pyproject.toml) for the current Python requirements. Model terms are listed separately below.

## Python Packages

| Package | Version | License | URL |
|---------|---------|---------|-----|
| mlx | >=0.5.0 | MIT | https://github.com/ml-explore/mlx |
| mlx-whisper | >=0.1.0 | MIT | https://github.com/ml-explore/mlx-examples |
| mlx-lm | >=0.31.3 | MIT | https://github.com/ml-explore/mlx-examples |
| sounddevice | >=0.4.6 | MIT | https://github.com/spatialaudio/python-sounddevice |
| scipy | >=1.10.0 | BSD-3-Clause | https://github.com/scipy/scipy |
| numpy | >=1.24.0 | BSD-3-Clause | https://github.com/numpy/numpy |
| pyperclip | >=1.8.2 | BSD-3-Clause | https://github.com/asweigart/pyperclip |
| pynput | >=1.7.6 | LGPLv3 | https://github.com/moses-palmer/pynput |
| rumps | >=0.4.0 | BSD-3-Clause | https://github.com/jaredks/rumps |
| parakeet-mlx | >=0.1.0 | Apache-2.0 | https://github.com/senstella/parakeet-mlx |
| python-dotenv | >=1.0.0 | BSD-3-Clause | https://github.com/theskumar/python-dotenv |

### Development

| Package | Version | License | URL |
|---------|---------|---------|-----|
| pytest | >=7.0 | MIT | https://github.com/pytest-dev/pytest |
| mypy | >=1.0 | MIT | https://github.com/python/mypy |
| ruff | >=0.1.0 | MIT | https://github.com/astral-sh/ruff |

## ML Models

| Model | License | URL |
|-------|---------|-----|
| parakeet-ultra-coreml | CC-BY-4.0 | https://huggingface.co/FluidInference/parakeet-ultra-coreml |
| parakeet-tdt-0.6b-v3-coreml | CC-BY-4.0 | https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml |
| parakeet-tdt-0.6b-v3 | CC-BY-4.0 | https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3 |
| whisper-large-v3-turbo | MIT | https://huggingface.co/openai/whisper-large-v3-turbo |
| Qwen3-ASR-0.6B-8bit | Apache-2.0 | https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit |
| Qwen2.5-1.5B-Instruct-4bit | Apache-2.0 | https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit |
| Qwen3.5-2B-4bit | Apache-2.0 | https://huggingface.co/mlx-community/Qwen3.5-2B-4bit |
| Qwen3.5-4B-MLX-4bit | Apache-2.0 | https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit |
| Qwen2.5-3B-Instruct-4bit | Qwen Research (non-commercial) | https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit |

Dictate downloads these models from their authors and does not include them. Qwen2.5-3B was the Quality model up to version 2.5.5. Newer versions do not use it, but it stays on disk until you delete it.

## License Compatibility

All dependencies are compatible with the MIT license of this project.

**Note:** pynput is licensed under LGPLv3, which is compatible with MIT when used as a library (dynamically linked). No modifications to pynput source code are distributed with this project.
