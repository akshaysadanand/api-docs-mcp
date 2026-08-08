import tempfile
import os
import shutil

from api_docs_mcp.storage.link_graph import LinkGraphStore


def test_link_graph_crud():
    temp_dir = tempfile.mkdtemp()
    try:
        store = LinkGraphStore(data_dir=temp_dir)
        language = "android"
        library = "jetpack-compose"

        # Initially empty
        assert store.load(language, library) == {}

        # Save graph
        graph = {
            "https://developer.android.com/develop/ui/compose": [
                "https://developer.android.com/develop/ui/compose/layouts",
                "https://developer.android.com/develop/ui/compose/state",
            ],
            "https://developer.android.com/develop/ui/compose/layouts": [
                "https://developer.android.com/develop/ui/compose/layouts/basics",
            ],
        }
        store.save(language, library, graph)

        # Load graph
        loaded = store.load(language, library)
        assert len(loaded) == 2
        assert loaded["https://developer.android.com/develop/ui/compose"] == [
            "https://developer.android.com/develop/ui/compose/layouts",
            "https://developer.android.com/develop/ui/compose/state",
        ]

        # Delete graph
        assert store.delete(language, library) is True
        assert store.load(language, library) == {}
        assert store.delete(language, library) is False

        print("LinkGraphStore test: PASSED")
    finally:
        shutil.rmtree(temp_dir)


def test_link_graph_replay_depth_computation():
    """Verify BFS depth computation from persisted link graph."""
    from collections import deque
    from api_docs_mcp.ingestion.chunker import normalize_url

    start_url = "https://example.com/docs/"
    norm_start = normalize_url(start_url)
    max_depth = 2

    # Graph with depths: start (0) -> pageA (1) -> pageB (2) -> pageC (3 - over max_depth)
    initial_link_graph = {
        "https://example.com/docs/": [
            "https://example.com/docs/pageA",
        ],
        "https://example.com/docs/pageA/": [  # trailing slash to test normalization
            "https://example.com/docs/pageB",
        ],
        "https://example.com/docs/pageB": [
            "https://example.com/docs/pageC",
        ],
    }

    # Simulate already indexed start_url and pageA
    skip_urls = {
        normalize_url("https://example.com/docs/"),
        normalize_url("https://example.com/docs/pageA"),
    }

    link_graph = {}
    for parent_url, child_urls in initial_link_graph.items():
        norm_parent = normalize_url(parent_url)
        norm_children = [normalize_url(c) for c in child_urls]
        link_graph[norm_parent] = norm_children

    visited = set(skip_urls)
    queue = deque()

    # Replay logic from crawler.py
    url_to_depth = {norm_start: 0}
    bfs_queue = deque([(norm_start, 0)])

    def _is_same_scope(url: str) -> bool:
        return url.startswith("https://example.com/docs")

    while bfs_queue:
        parent, depth = bfs_queue.popleft()
        if depth >= max_depth:
            continue
        for child in link_graph.get(parent, []):
            if _is_same_scope(child) and child not in url_to_depth:
                url_to_depth[child] = depth + 1
                bfs_queue.append((child, depth + 1))

    for url, depth in url_to_depth.items():
        if url not in visited:
            queue.append((url, depth))
            visited.add(url)

    # pageB is at depth 2 and not in skip_urls -> should be in queue with depth=2
    assert len(queue) == 1
    queued_url, queued_depth = queue.popleft()
    assert queued_url == "https://example.com/docs/pageB"
    assert queued_depth == 2

    # pageC is at depth 3 (exceeds max_depth 2) -> should NOT be in queue
    assert "https://example.com/docs/pageC" not in url_to_depth

    print("Link graph BFS depth replay test: PASSED")


if __name__ == "__main__":
    test_link_graph_crud()
    test_link_graph_replay_depth_computation()
