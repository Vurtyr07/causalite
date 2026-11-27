import networkx as nx


def build_dag(nodes: list[str], edges: list[tuple[str, str]]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    for source, target in edges:
        if source not in nodes or target not in nodes:
            raise ValueError("Every edge endpoint must be an available variable.")
        graph.add_edge(source, target)
    return graph


def build_assumption_graph(nodes: list[str], outcome: str) -> nx.DiGraph:
    """Starter graph: every other variable points at the outcome."""
    if outcome not in nodes:
        raise ValueError("The outcome must be an available variable.")
    return build_dag(
        nodes,
        [(variable, outcome) for variable in nodes if variable != outcome],
    )


def validate_dag(graph: nx.DiGraph) -> tuple[bool, str]:
    if graph.number_of_nodes() == 0:
        return False, "The causal graph has no variables."
    try:
        cycle = list(nx.find_cycle(graph))
        return False, f"Causal graphs must be acyclic. Cycle found: {cycle}"
    except nx.NetworkXNoCycle:
        return True, "Valid directed acyclic graph."


def add_edge(graph: nx.DiGraph, source: str, target: str) -> tuple[nx.DiGraph, str]:
    if source not in graph or target not in graph:
        return graph, "Both edge endpoints must be available variables."
    if source == target:
        return graph, "A variable cannot cause itself."
    candidate = graph.copy()
    candidate.add_edge(source, target)
    valid, message = validate_dag(candidate)
    if not valid:
        return graph, message
    return candidate, "Edge added."


def remove_edge(graph: nx.DiGraph, source: str, target: str) -> nx.DiGraph:
    candidate = graph.copy()
    if candidate.has_edge(source, target):
        candidate.remove_edge(source, target)
    return candidate


def graph_from_edges(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> tuple[nx.DiGraph | None, str]:
    """Build a graph from proposed edges, silently dropping unusable ones.

    Returns ``(graph, message)``. Self-loops, unknown variables, duplicates
    and edges that would create a cycle are skipped and reported.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    skipped = []
    for source, target in edges:
        if source not in graph or target not in graph or source == target:
            skipped.append(f"{source} -> {target}")
            continue
        candidate = graph.copy()
        candidate.add_edge(source, target)
        if not nx.is_directed_acyclic_graph(candidate):
            skipped.append(f"{source} -> {target} (would create a cycle)")
            continue
        graph = candidate
    message = f"{graph.number_of_edges()} edge(s) accepted."
    if skipped:
        message += " Skipped: " + "; ".join(skipped) + "."
    return graph, message
