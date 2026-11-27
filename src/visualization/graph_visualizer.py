import networkx as nx
import plotly.graph_objects as go

from src.utils.constants import DEFAULT_RANDOM_SEED


def graph_figure(
    graph: nx.DiGraph,
    intervention: str | None = None,
    outcome: str | None = None,
):
    if graph.number_of_nodes() == 0:
        return go.Figure()
    positions = nx.spring_layout(graph, seed=DEFAULT_RANDOM_SEED)
    edge_x, edge_y = [], []
    for source, target in graph.edges():
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.5, color="#7F8C8D"),
            hoverinfo="none",
        )
    )
    node_x = [positions[node][0] for node in graph.nodes()]
    node_y = [positions[node][1] for node in graph.nodes()]
    colors = [
        "#F4A261"
        if node == intervention
        else "#E76F51"
        if node == outcome
        else "#5CDB95"
        for node in graph.nodes()
    ]
    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=list(graph.nodes()),
            textposition="bottom center",
            marker=dict(size=28, color=colors, line=dict(width=1, color="#2C3E50")),
            hovertext=list(graph.nodes()),
        )
    )
    for source, target in graph.edges():
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        figure.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1,
            arrowcolor="#7F8C8D",
        )
    figure.update_layout(
        title="Assumed Causal DAG",
        showlegend=False,
        template="plotly_white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return figure
