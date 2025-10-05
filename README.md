# Logit Lens

This is a tool for visualizing the logits of a model.

# Setup

```bash
pip install uv
uv sync
```

## Usage

```bash
python main.py --help
                                                                                                           
 Usage: main.py [OPTIONS] COMMAND [ARGS]...                                                                
                                                                                                           
╭─ Options ───────────────────────────────────────────────────────────────────────────────────────────────╮
│ --install-completion          Install completion for the current shell.                                 │
│ --show-completion             Show completion for the current shell, to copy it or customize the        │
│                               installation.                                                             │
│ --help                        Show this message and exit.                                               │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Commands ──────────────────────────────────────────────────────────────────────────────────────────────╮
│ ll                                                                                                      │
│ compare   Plot heatmap showing activation similarity between different queries. Compares how similar    │
│           the hidden states are for different input queries.                                            │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────╯

```

Inspired by [previous work](https://gist.githubusercontent.com/vgel/025ad6af9ac7f3bc194966b03ea68606/raw/3ee106d33f8e4c6e0c58ac730bf4cbdca5f55716/emoji_logitlens.py)