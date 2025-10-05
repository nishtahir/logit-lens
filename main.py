from rich.console import Console
from rich.table import Table
import gc
import typer
from pathlib import Path
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from torch.nn.functional import cosine_similarity

app = typer.Typer()


@app.command("ll")
def logit_lens(
    query: str = "heart",
    temperature: float = 0.01,
    max_new_tokens: int = 3,
    topk: int = 5,
    model_name: str = "microsoft/Phi-4-mini-Instruct",
    output_file: str = None,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="mps")

    messages = [
        {"role": "user", "content": f"Is there a {query} emoji?"},
        {"role": "assistant", "content": f"Yes, there is a {query} emoji:"},
    ]
    input_chat = tokenizer.apply_chat_template(
        messages,
        continue_final_message=True,
        tokenize=False,
    )
    input_ids = tokenizer(
        input_chat,
        return_tensors="pt",
    ).to(model.device)

    model.generate(
        **input_ids,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        streamer=TextStreamer(tokenizer),
    )

    logit_lens: list[list[torch.Tensor]] = []
    topk_indices: list[list[torch.Tensor]] = []
    all_hidden_states: list[list[torch.Tensor]] = []

    for _ in range(3):
        generated = torch.tensor([[ll[-1] for ll in logit_lens]]).to(
            model.device,
            dtype=input_ids.input_ids.dtype,
        )
        out = model(
            input_ids=torch.hstack((input_ids.input_ids, generated)),
            output_hidden_states=True,
        )
        logit_lens.append([])
        topk_indices.append([])
        all_hidden_states.append([])
        for hidden in out.hidden_states:
            ll = torch.log_softmax(model.lm_head(hidden[0, -1, :]), dim=-1)
            logit_lens[-1].append(ll.argmax().item())
            topk_indices[-1].append(ll.topk(topk).indices.tolist())
            # Save the hidden state activations (detach and move to CPU to save memory)
            all_hidden_states[-1].append(hidden[0, -1, :].detach().cpu())
        del out
        gc.collect()
        torch.cuda.empty_cache()

    rich_table = Table(show_header=True, header_style="bold magenta")
    rich_table.add_column("Layer", style="dim")
    rich_table.add_column("Token 0", style="dim")
    rich_table.add_column("Token 1", style="dim")
    rich_table.add_column("Token 2", style="dim")
    rich_table.add_column("Merged", style="dim")
    rich_table.add_column("Topk", style="dim")

    for i, x in enumerate(zip(*logit_lens)):
        layer = str(i)

        tokens = []
        for token in x:
            tokens.append(f"{token} {tokenizer.convert_ids_to_tokens(token)}")
        merged = tokenizer.decode(list(x))

        layer_topk = [tokenizer.convert_ids_to_tokens(j) for j in topk_indices[0][i]]

        rich_table.add_row(
            layer,
            tokens[0],
            tokens[1],
            tokens[2],
            merged,
            ", ".join(layer_topk),
        )

    console = Console()
    console.print(rich_table)

    # Save activations to file
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"activations_{query}_{timestamp}.pt"
    
    output_path = Path(output_file)
    
    # Prepare data for saving
    save_data = {
        "metadata": {
            "query": query,
            "model_name": model_name,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "topk": topk,
            "timestamp": datetime.now().isoformat(),
            "input_chat": input_chat,
        },
        "logit_lens": logit_lens,
        "topk_indices": topk_indices,
        "hidden_states": all_hidden_states,
    }
    
    torch.save(save_data, output_path)
    console.print(f"\n[green]✓[/green] Activations saved to: {output_path}")


@app.command("compare")
def compare(
    files: list[str] = typer.Argument(..., help="Activation files to compare"),
    output_plot: str = "query_similarity_heatmap.png",
    metric: str = typer.Option("cosine", help="Similarity metric: 'cosine' or 'euclidean'"),
    per_layer: bool = typer.Option(False, help="Show similarity per layer instead of averaged"),
    token_idx: int = typer.Option(0, help="Which token to analyze (default: 0)"),
):
    """
    Plot heatmap showing activation similarity between different queries.
    Compares how similar the hidden states are for different input queries.
    """
    console = Console()
    console.print(f"[cyan]Loading {len(files)} activation files...[/cyan]")
    
    # Load all files
    loaded_data = []
    query_labels = []
    
    for file in files:
        file_path = Path(file)
        if not file_path.exists():
            console.print(f"[red]Error: File not found: {file}[/red]")
            raise typer.Exit(1)
        
        data = torch.load(file_path)
        loaded_data.append(data)
        query = data['metadata']['query']
        query_labels.append(query)
        console.print(f"  ✓ Loaded: {file_path.name} (query: {query})")
    
    # Extract hidden states for the specified token
    all_hidden_states = []
    for data in loaded_data:
        if token_idx >= len(data["hidden_states"]):
            console.print(f"[red]Error: Token index {token_idx} not found in some files[/red]")
            raise typer.Exit(1)
        all_hidden_states.append(data["hidden_states"][token_idx])
    
    n_queries = len(all_hidden_states)
    n_layers = len(all_hidden_states[0])
    
    if per_layer:
        # Create one heatmap per layer showing query-to-query similarity
        n_cols = min(4, n_layers)
        n_rows = (n_layers + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows))
        axes = axes.flatten() if n_layers > 1 else [axes]
        
        for layer_idx in range(n_layers):
            similarity_matrix = np.zeros((n_queries, n_queries))
            
            for i in range(n_queries):
                for j in range(n_queries):
                    if i == j:
                        similarity_matrix[i, j] = 1.0
                    elif i < j:
                        h_i = all_hidden_states[i][layer_idx]
                        h_j = all_hidden_states[j][layer_idx]
                        
                        if metric == "cosine":
                            sim = cosine_similarity(h_i.unsqueeze(0), h_j.unsqueeze(0)).item()
                        elif metric == "euclidean":
                            dist = torch.norm(h_i - h_j).item()
                            sim = 1.0 / (1.0 + dist)
                        else:
                            sim = 0.0
                        
                        similarity_matrix[i, j] = sim
                        similarity_matrix[j, i] = sim
            
            ax = axes[layer_idx]
            sns.heatmap(
                similarity_matrix,
                annot=True,
                fmt=".3f",
                cmap="RdYlGn",
                square=True,
                cbar_kws={"label": f"{metric.capitalize()} Similarity"},
                xticklabels=query_labels,
                yticklabels=query_labels,
                ax=ax,
                vmin=0 if metric == "cosine" else None,
                vmax=1.0,
            )
            ax.set_title(f"Layer {layer_idx}", fontsize=11, fontweight="bold")
            ax.tick_params(axis='x', rotation=45)
            ax.tick_params(axis='y', rotation=0)
        
        # Hide extra subplots
        for idx in range(n_layers, len(axes)):
            axes[idx].set_visible(False)
    else:
        # Create single heatmap with averaged similarity across all layers
        similarity_matrix = np.zeros((n_queries, n_queries))
        
        for i in range(n_queries):
            for j in range(n_queries):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                elif i < j:
                    # Average similarity across all layers
                    layer_similarities = []
                    for layer_idx in range(n_layers):
                        h_i = all_hidden_states[i][layer_idx]
                        h_j = all_hidden_states[j][layer_idx]
                        
                        if metric == "cosine":
                            sim = cosine_similarity(h_i.unsqueeze(0), h_j.unsqueeze(0)).item()
                        elif metric == "euclidean":
                            dist = torch.norm(h_i - h_j).item()
                            sim = 1.0 / (1.0 + dist)
                        else:
                            sim = 0.0
                        
                        layer_similarities.append(sim)
                    
                    avg_sim = np.mean(layer_similarities)
                    similarity_matrix[i, j] = avg_sim
                    similarity_matrix[j, i] = avg_sim
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            similarity_matrix,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            square=True,
            cbar_kws={"label": f"Average {metric.capitalize()} Similarity"},
            xticklabels=query_labels,
            yticklabels=query_labels,
            ax=ax,
            vmin=0 if metric == "cosine" else None,
            vmax=1.0,
        )
        ax.set_title(f"Query Similarity (Token {token_idx}, Averaged Across {n_layers} Layers)", 
                     fontsize=14, fontweight="bold")
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_plot, dpi=300, bbox_inches='tight')
    console.print(f"\n[green]✓[/green] Heatmap saved to: {output_plot}")
    
    # Show detailed statistics
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Query Pair", style="cyan", width=30)
    table.add_column("Avg Similarity", justify="right")
    table.add_column("Min (across layers)", justify="right")
    table.add_column("Max (across layers)", justify="right")
    
    for i in range(n_queries):
        for j in range(i + 1, n_queries):
            layer_similarities = []
            for layer_idx in range(n_layers):
                h_i = all_hidden_states[i][layer_idx]
                h_j = all_hidden_states[j][layer_idx]
                
                if metric == "cosine":
                    sim = cosine_similarity(h_i.unsqueeze(0), h_j.unsqueeze(0)).item()
                else:
                    dist = torch.norm(h_i - h_j).item()
                    sim = 1.0 / (1.0 + dist)
                
                layer_similarities.append(sim)
            
            table.add_row(
                f"{query_labels[i]} ↔ {query_labels[j]}",
                f"{np.mean(layer_similarities):.4f}",
                f"{np.min(layer_similarities):.4f}",
                f"{np.max(layer_similarities):.4f}",
            )
    
    console.print("\n")
    console.print(table)


if __name__ == "__main__":
    app()
