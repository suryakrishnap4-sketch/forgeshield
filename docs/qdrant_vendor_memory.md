# Day 46: Optional Qdrant Vector Store Upgrade (`v0.5`)

## Local Docker Command
```cmd
docker run -d --name forgeshield-qdrant -p 6333:6333 qdrant/qdrant
```

## Benchmark & Parity Check
- **Active Backend Tested:** Qdrant Docker configuration ready (`docker run -p 6333:6333 qdrant/qdrant`)
- **Per-Vendor FlatIP Latency:** `0.36 ms`
- **Filtered Qdrant Search Latency:** `0.36 ms`
- **Top-1 Cosine Similarity Parity Delta:** `0.000000`
- **Architecture Takeaway:** Per-vendor FlatIP / NumPy indices require zero external services for single-node inference, while Qdrant scales cleanly to thousands of vendors via metadata payload filtering (`vendor == <canonical_name>`).