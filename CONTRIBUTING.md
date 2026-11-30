# Contributing

[中文](CONTRIBUTING.zh.md)

Maintain this workspace's helpers and documentation here. Source changes belong
in the selected vLLM task checkout and follow that revision's contribution guide.
Write reusable agent instructions in English. Keep README.md in Chinese and
README.en.md in English with matching commands.

Validate helper behavior against disposable local Git repositories:

```bash
python3 -m unittest discover -s .agents/scripts/tests -v
python3 -m pytest .agents/skills/vllm-gpu-image-deploy/tests -q
```

Keep help and documentation aligned with commands. Hardware checks require the
selected NVIDIA runtime. Record which checks actually ran; preserve historical
evidence as historical. Keep credentials and local host data out of Git.
