# CSL7110 Assignment 4 — Clustering, Web Search, and PageRank

**Student:** Akash Bhardwaj
**Roll No:** M25DE1015
**Course:** CSL7110 — Big Data Analytics
**Institute:** IIIT Delhi, 2025

---

## Repository Structure

```
Assignment4/
│
├── M25DE1015_AkashBhardwaj_CSL7110_Assignment4.ipynb   # Main notebook
├── M25DE1015_AkashBhardwaj_CSL7110_Assignment4_Report.docx  # Submission report
├── README.md                                            # This file
│
└── data/
    ├── Q1_UCI_Spam/
    │   └── spambase.data                # UCI Spambase dataset (4601 x 58)
    ├── Q2_webSearch/
    │   ├── actions.txt                  # List of search engine actions
    │   ├── answers.txt                  # Expected query outputs
    │   └── webpages/                    # Plain webpage files (no extension)
    │       ├── stackoverflow
    │       ├── stack_datastructure_wiki
    │       ├── stack_cprogramming
    │       ├── stack_oracle
    │       └── stackmagazine
    └── PageRank/
        ├── small.txt                    # 100-node graph
        └── whole.txt                    # 1000-node, 8192-edge graph
```

---

## Environment & Dependencies

| Dependency | Version | Purpose |
|---|---|---|
| Python | 3.10 | Runtime |
| PySpark | 3.x | Parts 1 & 3 (Spark RDDs) |
| Java JDK | 11 | Required by Spark |

### Installation

```bash
pip install pyspark
```

> **Windows users:** Docker Desktop registers `kubernetes.docker.internal` in the hosts file,
> which interferes with Spark's local mode networking. See the Spark Setup section below.

---

## Part 1 — Clustering (Cells 1–6)

### What it does
Implements and benchmarks three clustering experiments on the UCI Spambase dataset using:
- **kcenter** — Farthest-First Traversal (2-approximation to optimal k-center)
- **kmeansPP** — k-Means++ probabilistic seeding (O(log k) approximation)
- **kmeansObj** — Average squared distance objective function

### Key parameters
```python
k  = 10   # number of final clusters
k1 = 20   # coreset size for Experiment 3 (must satisfy k < k1)
```

### Experiments
| # | Description |
|---|---|
| Exp 1 | `kcenter(P, k)` — pure farthest-first traversal |
| Exp 2 | `kmeansPP(P, k)` → `kmeansObj(P, centers)` |
| Exp 3 | `kcenter(P, k1)` → `kmeansPP(coreset, k)` → `kmeansObj(P, centers)` |

### Bug fixed
`Vectors.sqdist(a, b)` does not exist in modern PySpark.
**Fix:** use `a.squared_distance(b)` (instance method on `DenseVector`).
Affected: `kcenter`, `kmeansPP`, `kmeansObj`.

### How to run
Update `DATA_PATH` in Cell 2 to point to your local `spambase.data`, then run Cells 1–6 in order.

---

## Part 2 — Web Search / Inverted Index (Cells 7–15)

### What it does
Builds a search engine over plain-text webpages using:
- A custom hash table (`MyHashTable`) with polynomial rolling hash
- A full inverted index (`InvertedPageIndex`) storing word → positions
- A `SearchEngine` class exposing an `performAction()` interface

### Supported actions
```
addPage <page_name>
queryFindPagesWhichContainWord <word>
queryFindPositionsOfWordInAPage <word> <page_name>
```

### Tokenisation rules
- Punctuation `{}[]<>=().;,'"?#!-:` replaced with spaces
- Positions are **1-indexed** and count **all tokens including stop words**
- Stop words are excluded from the index but shift positions of later words
- Plural normalisation applied (e.g. `stacks` → `stack`, `queries` → `query`)
- All lookups normalise the query word through the same pipeline

### How to run
Update `ACTIONS_FILE`, `ANSWERS_FILE`, `PAGES_FOLDER` in Cell 15 to your local paths, then run Cells 7–15 in order.

---

## Part 3 — PageRank on Spark (Cells 16–19)

### What it does
Iterative PageRank using the random surfer model with teleportation:

```
r_new[v] = (1 - beta) / n  +  beta * sum_{u -> v} r[u] / out_degree(u)
```

| Parameter | Value |
|---|---|
| beta | 0.8 |
| iterations | 40 |
| Initial ranks | 1/n (uniform) |

### Graphs
| File | Nodes | Edges |
|---|---|---|
| small.txt | 100 | — |
| whole.txt | 1,000 | 8,192 |

### Implementation note
Due to PySpark worker connectivity issues in local mode on Windows with Docker Desktop,
the final implementation loads edges via `sc.textFile()` and iterates PageRank on
the driver using Python dicts. This avoids DAG lineage explosion and socket timeouts
while producing mathematically identical results.

### How to run
Update `SMALL_GRAPH` and `WHOLE_GRAPH` paths in Cells 17–18, then run Cells 16–19.

---

## Spark Setup on Windows (Important)

The default SparkSession config in Cell 1 includes fixes for common Windows issues:

```python
os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'

spark = SparkSession.builder \
    .config('spark.driver.host', '127.0.0.1') \
    .config('spark.driver.bindAddress', '127.0.0.1') \
    .config('spark.executor.host', '127.0.0.1') \       # prevents Docker hostname resolution
    .config('spark.python.worker.reuse', 'true') \      # avoids repeated worker spawning
    .getOrCreate()
```

If you still see `kubernetes.docker.internal` errors, comment out that line in
`C:\Windows\System32\drivers\etc\hosts` (requires Administrator) and restart the kernel.

---

## Running the Full Notebook

1. Start Jupyter and open the `.ipynb` file
2. Update all file paths (marked with `r'C:\Users\HP\...'`) to your local paths
3. Run all cells top to bottom: **Cell 1 → Cell 19**
4. Cell 19 stops the Spark session — re-run Cell 1 if you need to rerun anything

---

## Known Issues & Fixes Applied

| Cell | Issue | Fix |
|---|---|---|
| 3, 4, 5 | `AttributeError: Vectors has no attribute sqdist` | Replaced with `.squared_distance()` instance method |
| 1 | `Python worker failed to connect back` | Added `spark.executor.host=127.0.0.1` |
| 16 | Hanging after `Nodes: 100` printed | Switched to driver-side PageRank iteration |
| 16 | `HADOOP_HOME unset` on setCheckpointDir | Removed HDFS checkpointing |
| 16 | `localCheckpoint() returns None` | Dropped reassignment; used driver-side approach |
