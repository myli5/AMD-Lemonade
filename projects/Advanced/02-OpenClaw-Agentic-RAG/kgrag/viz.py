"""Render the knowledge graph (coloured by community) to a PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

from . import store  # noqa: E402

PALETTE = ["#4C8DF6", "#F2994A", "#27AE60", "#BB6BD9", "#EB5757", "#2D9CDB", "#F2C94C", "#6FCF97"]


def draw_graph(out: str, highlight: list[str] | None = None, size=(16, 9)) -> str:
    g = store.load_graph()
    und = nx.Graph(g)
    pos = nx.spring_layout(und, seed=7, k=1.4)
    hl = {h.lower() for h in (highlight or [])}
    fig, ax = plt.subplots(figsize=size, dpi=120)
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")
    colors = [PALETTE[g.nodes[n].get("community", 7) % len(PALETTE)] for n in und]
    sizes = [900 if n in hl else 380 for n in und]
    nx.draw_networkx_edges(und, pos, ax=ax, edge_color="#3a3f4b", width=1.2)
    nx.draw_networkx_nodes(und, pos, ax=ax, node_color=colors, node_size=sizes,
                           edgecolors=["white" if n in hl else "none" for n in und], linewidths=2.5)
    nx.draw_networkx_labels(und, pos, ax=ax, labels={n: g.nodes[n]["name"] for n in und},
                            font_size=8, font_color="#e6e6e6")
    edge_labels = {(u, v): d["relation"] for u, v, d in g.edges(data=True)}
    nx.draw_networkx_edge_labels(und, pos, edge_labels=edge_labels, ax=ax, font_size=6,
                                 font_color="#9aa0aa", bbox=dict(alpha=0))
    ax.set_title(f"Knowledge graph: {g.number_of_nodes()} entities, {g.number_of_edges()} relations, "
                 f"{len(store.load_communities())} communities", color="white", fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
