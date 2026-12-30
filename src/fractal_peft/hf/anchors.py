"""Built-in 32-sample Universal Prior Anchor Pack for zero-config prior shielding.

Provides license-clean, multi-domain anchor sequences covering encyclopedic science
and history prose, multi-step mathematical derivations, Python/SQL code blocks, and
structured JSON/tool-use instruction turns so contrastive porous-media percolation
(extending Öncü Kayalar and Ayşe Erzan, Phys. Rev. E 60(6), 7600-7603, 1999) can
estimate general-capability Fisher obstacles automatically in ~1-2 seconds.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

UNIVERSAL_PRIOR_ANCHORS: tuple[str, ...] = (
    # --- 1..8: Encyclopedic Science, Physics, and History Prose ---
    (
        "In statistical physics, an elastic interface driven through a quenched disordered "
        "medium exhibits a depinning transition separating a trapped regime from steady motion. "
        "As analyzed by Öncü Kayalar and Ayşe Erzan for pinned interfaces with inertia, momentum "
        "carried by advancing sites enables local surges across slightly unfavorable capillary "
        "barriers while preserving scale-invariant fractal roughness near criticality. Away from "
        "the critical threshold, finite correlation lengths govern avalanche size distributions."
    ),
    (
        "During eukaryotic DNA replication, helicase unwinds the double helix at replication "
        "origins to establish bidirectional forks stabilized by single-strand binding proteins. "
        "DNA polymerase synthesizes the leading strand continuously in the five-prime to "
        "three-prime direction, whereas the lagging strand is assembled discontinuously as "
        "Okazaki fragments primed by RNA primase and subsequently sealed into a continuous "
        "phosphodiester backbone by ATP-dependent DNA ligase."
    ),
    (
        "Plate tectonics unifies continental drift and seafloor spreading by treating Earth's "
        "lithosphere as rigid caps moving over the ductile asthenosphere. Symmetric bands of "
        "thermoremanent magnetization preserved in basaltic crust on either side of mid-ocean "
        "ridges record geomagnetic polarity reversals and calibrate spreading rates. At "
        "convergent margins, dense oceanic lithosphere subducts into the mantle, driving "
        "calc-alkaline arc volcanism and deep-focus seismic zones."
    ),
    (
        "The fifteenth-century introduction of movable metal type in Mainz transformed European "
        "scholarly communication by standardizing editions and sharply lowering reproduction "
        "costs. Printed astronomical tables, polyglot lexicons, and anatomical atlases allowed "
        "dispersed observers to cross-check measurements against identical reference figures. "
        "Within five decades, commercial print shops linked university towns and maritime trade "
        "hubs into a resilient republic of letters."
    ),
    (
        "Maxwell's equations unify electricity, magnetism, and optics by adding the displacement "
        "current term to Ampere's circuital law, ensuring charge conservation in time-varying "
        "fields. In vacuum, taking the curl of Faraday's law of induction and substituting the "
        "curl of the magnetic field yields transverse wave equations propagating at speed "
        "c = 1 / sqrt(mu_0 * epsilon_0). Accelerated charges radiate energy outward as "
        "mutually perpendicular electric and magnetic oscillations."
    ),
    (
        "Stellar nucleosynthesis forges elements heavier than helium inside hydrostatic burning "
        "shells of massive stars. Once core hydrogen is exhausted, gravitational contraction "
        "raises temperatures sufficiently for the triple-alpha process to fuse helium-4 nuclei "
        "into carbon-12 and oxygen-16. Iron-peak nuclei mark the maximum nuclear binding energy "
        "per nucleon, so heavier isotopes arise primarily through rapid and slow neutron-capture "
        "chains in core-collapse supernovae and asymptotic giant branch stars."
    ),
    (
        "Adaptive immunity relies on somatic recombination of variable, diversity, and joining "
        "gene segments to generate vast repertoires of B-cell and T-cell antigen receptors. "
        "Dendritic cells present processed peptide fragments bound to major histocompatibility "
        "complex molecules alongside costimulatory signals inside secondary lymphoid organs. "
        "Clonal selection expands high-affinity lymphocytes and establishes long-lived memory "
        "populations capable of rapid secondary responses upon re-exposure."
    ),
    (
        "Claude Shannon formalized information theory by defining the entropy H(X) of a discrete "
        "random variable as the expected negative logarithm of its probability mass function. "
        "The source coding theorem proves that lossless compression cannot achieve an average "
        "codeword length strictly below H(X) bits per symbol, while the noisy-channel coding "
        "theorem establishes that reliable transmission with arbitrarily small error probability "
        "is achievable at any rate below the mutual-information channel capacity."
    ),
    # --- 9..16: Multi-Step Arithmetic, Algebra, and Modular Derivations ---
    (
        "Problem: Find the smallest positive integer x satisfying x === 3 (mod 7), "
        "x === 4 (mod 9), and x === 8 (mod 11).\n"
        "Derivation: Combine the first two congruences via x = 7k + 3. Requiring 7k + 3 === 4 "
        "(mod 9) gives 7k === 1 (mod 9); since 7 * 4 = 28 === 1 (mod 9), k === 4 (mod 9), so "
        "x === 31 (mod 63). Next write x = 63m + 31 and impose 63m + 31 === 8 (mod 11). Reducing "
        "modulo 11 gives 8m + 9 === 8 (mod 11), hence 8m === 10 (mod 11). Multiplying by 7 "
        "(since 7 * 8 = 56 === 1 mod 11) yields m === 70 === 4 (mod 11). Therefore "
        "x = 63 * 4 + 31 = 252 + 31 = 283."
    ),
    (
        "Problem: Let r and s be the roots of 2x^2 - 7x + 4 = 0. Compute r^3 + s^3 exactly.\n"
        "Derivation: By Vieta's formulas, r + s = 7/2 and r * s = 4/2 = 2. Using the algebraic "
        "identity r^3 + s^3 = (r + s)^3 - 3rs(r + s), substitute the symmetric sums: "
        "(7/2)^3 - 3 * 2 * (7/2) = 343/8 - 21 = 343/8 - 168/8 = 175/8. Verification via "
        "2r^3 = 7r^2 - 4r confirms r^3 + s^3 = (7/2)(r^2 + s^2) - 2(r + s) = "
        "(7/2)(33/4) - 7 = 231/8 - 56/8 = 175/8."
    ),
    (
        "Problem: A rare condition affects 0.5% of a population. A diagnostic assay has 98% "
        "sensitivity (true positive rate) and 96% specificity (true negative rate). Compute the "
        "posterior probability that an individual who tests positive has the condition.\n"
        "Derivation: Let D denote the condition (P(D) = 0.005, P(~D) = 0.995). True positive "
        "joint probability is P(+|D)P(D) = 0.98 * 0.005 = 0.0049. False positive joint "
        "probability is P(+|~D)P(~D) = 0.04 * 0.995 = 0.0398. By Bayes' theorem, "
        "P(D|+) = 0.0049 / (0.0049 + 0.0398) = 49 / 447 ≈ 0.10962 (10.96%)."
    ),
    (
        "Problem: Compute the eigenvalues and determinant of A = [[5, -2], [-2, 8]], and "
        "evaluate tr(A^2).\n"
        "Derivation: The characteristic polynomial is det(A - lambda I) = (5 - lambda)(8 - lambda) "
        "- 4 = lambda^2 - 13*lambda + 36 = (lambda - 4)(lambda - 9). Thus the eigenvalues are "
        "lambda_1 = 4 and lambda_2 = 9, giving det(A) = 4 * 9 = 36 and tr(A) = 4 + 9 = 13. "
        "Since eigenvalues of A^2 are lambda_1^2 and lambda_2^2, tr(A^2) = 16 + 81 = 97."
    ),
    (
        "Problem: Evaluate the closed-form sum S = sum_{k=0}^{5} 3 * 2^k and verify via "
        "termwise addition.\n"
        "Derivation: Factoring out the constant 3 gives S = 3 * sum_{k=0}^{5} 2^k. Applying the "
        "finite geometric series formula sum_{k=0}^{n} q^k = (q^{n+1} - 1) / (q - 1) for q = 2 "
        "and n = 5 yields S = 3 * (2^6 - 1) / (2 - 1) = 3 * (64 - 1) = 189. Termwise check: "
        "3 + 6 + 12 + 24 + 48 + 96 = 189."
    ),
    (
        "Problem: Compute the definite integral I = integral_{0}^{1} x * exp(2x) dx.\n"
        "Derivation: Integrate by parts setting u = x (du = dx) and dv = exp(2x) dx "
        "(v = (1/2) exp(2x)). Then I = [(1/2) x * exp(2x)]_{0}^{1} - integral_{0}^{1} "
        "(1/2) exp(2x) dx = (1/2) exp(2) - [(1/4) exp(2x)]_{0}^{1} = (1/2) exp(2) - "
        "((1/4) exp(2) - 1/4) = (1/4) exp(2) + 1/4 = (e^2 + 1) / 4."
    ),
    (
        "Problem: A 3 kg cart moving east at 6 m/s collides elastically head-on with a 1 kg "
        "cart moving west at 2 m/s. Find both final velocities.\n"
        "Derivation: Take east as positive so v1_i = +6 and v2_i = -2. In a 1D elastic "
        "collision, v1_f = ((m1 - m2) v1_i + 2 m2 v2_i) / (m1 + m2) = (2 * 6 + 2 * (-2)) / 4 "
        "= 8 / 4 = +2 m/s, and v2_f = (2 m1 v1_i + (m2 - m1) v2_i) / (m1 + m2) = "
        "(6 * 6 + (-2)(-2)) / 4 = 40 / 4 = +10 m/s. Momentum check: 3(2) + 1(10) = 16 = 18 - 2."
    ),
    (
        "Problem: Pump A fills a 1200-liter tank in 15 hours, Pump B fills it in 20 hours, and "
        "drain valve C empties a full tank in 30 hours. If A, B, and C operate simultaneously "
        "starting from 180 liters, how many hours until the tank is full?\n"
        "Derivation: Hourly net rate is 1200/15 + 1200/20 - 1200/30 = 80 + 60 - 40 = 100 L/h. "
        "Remaining volume required is 1200 - 180 = 1020 liters. Time = 1020 / 100 = 10.2 hours "
        "(10 hours and 12 minutes)."
    ),
    # --- 17..24: Python, SQL, and Algorithmic Code Blocks ---
    (
        "```python\n"
        "import heapq\n\n"
        "def dijkstra_shortest_paths(graph: dict[str, list[tuple[str, float]]], source: str) -> dict[str, float]:\n"
        "    dist: dict[str, float] = {source: 0.0}\n"
        "    pq: list[tuple[float, str]] = [(0.0, source)]\n"
        "    while pq:\n"
        "        d_u, u = heapq.heappop(pq)\n"
        "        if d_u > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, weight in graph.get(u, ()):\n"
        "            cand = d_u + weight\n"
        "            if cand < dist.get(v, float('inf')):\n"
        "                dist[v] = cand\n"
        "                heapq.heappush(pq, (cand, v))\n"
        "    return dist\n"
        "```"
    ),
    (
        "```sql\n"
        "WITH daily_revenue AS (\n"
        "    SELECT\n"
        "        merchant_id,\n"
        "        CAST(settled_at AS DATE) AS tx_date,\n"
        "        SUM(amount_cents) / 100.0 AS net_usd\n"
        "    FROM ledger_entries\n"
        "    WHERE status = 'SETTLED'\n"
        "    GROUP BY merchant_id, CAST(settled_at AS DATE)\n"
        ")\n"
        "SELECT\n"
        "    merchant_id,\n"
        "    tx_date,\n"
        "    net_usd,\n"
        "    SUM(net_usd) OVER (\n"
        "        PARTITION BY merchant_id\n"
        "        ORDER BY tx_date\n"
        "        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW\n"
        "    ) AS rolling_7d_usd\n"
        "FROM daily_revenue\n"
        "ORDER BY merchant_id, tx_date;\n"
        "```"
    ),
    (
        "```python\n"
        "from collections import OrderedDict\n\n"
        "class BoundedLRUCache:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        if capacity < 1:\n"
        "            raise ValueError('capacity must be >= 1')\n"
        "        self.capacity = capacity\n"
        "        self._store: OrderedDict[str, int] = OrderedDict()\n\n"
        "    def get(self, key: str) -> int | None:\n"
        "        if key not in self._store:\n"
        "            return None\n"
        "        self._store.move_to_end(key)\n"
        "        return self._store[key]\n\n"
        "    def put(self, key: str, value: int) -> None:\n"
        "        self._store[key] = value\n"
        "        self._store.move_to_end(key)\n"
        "        if len(self._store) > self.capacity:\n"
        "            self._store.popitem(last=False)\n"
        "```"
    ),
    (
        "```python\n"
        "def min_ship_capacity(weights: list[int], max_days: int) -> int:\n"
        "    lo, hi = max(weights), sum(weights)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        days_used, cur_load = 1, 0\n"
        "        for w in weights:\n"
        "            if cur_load + w > mid:\n"
        "                days_used += 1\n"
        "                cur_load = 0\n"
        "            cur_load += w\n"
        "        if days_used <= max_days:\n"
        "            hi = mid\n"
        "        else:\n"
        "            lo = mid + 1\n"
        "    return lo\n"
        "```"
    ),
    (
        "```python\n"
        "import torch\n"
        "import torch.nn as nn\n\n"
        "class RMSNorm(nn.Module):\n"
        "    def __init__(self, dim: int, eps: float = 1e-6) -> None:\n"
        "        super().__init__()\n"
        "        self.eps = eps\n"
        "        self.weight = nn.Parameter(torch.ones(dim))\n\n"
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)\n"
        "        return (x.float() * rms).to(x.dtype) * self.weight\n"
        "```"
    ),
    (
        "```sql\n"
        "SELECT\n"
        "    c.cohort_month,\n"
        "    COUNT(DISTINCT c.user_id) AS cohort_users,\n"
        "    COUNT(DISTINCT a.user_id) AS retained_m3_users,\n"
        "    ROUND(100.0 * COUNT(DISTINCT a.user_id) / NULLIF(COUNT(DISTINCT c.user_id), 0), 2) AS pct_m3\n"
        "FROM user_cohorts AS c\n"
        "LEFT JOIN monthly_active_events AS a\n"
        "    ON a.user_id = c.user_id\n"
        "   AND a.month_offset = 3\n"
        "GROUP BY c.cohort_month\n"
        "HAVING COUNT(DISTINCT c.user_id) >= 50\n"
        "ORDER BY c.cohort_month DESC;\n"
        "```"
    ),
    (
        "```python\n"
        "from collections import deque\n\n"
        "def topological_order(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
        "    adj: list[list[int]] = [[] for _ in range(num_nodes)]\n"
        "    indeg = [0] * num_nodes\n"
        "    for u, v in edges:\n"
        "        adj[u].append(v)\n"
        "        indeg[v] += 1\n"
        "    q = deque(i for i, d in enumerate(indeg) if d == 0)\n"
        "    order: list[int] = []\n"
        "    while q:\n"
        "        u = q.popleft()\n"
        "        order.append(u)\n"
        "        for v in adj[u]:\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0:\n"
        "                q.append(v)\n"
        "    if len(order) != num_nodes:\n"
        "        raise ValueError('Cycle detected in directed graph')\n"
        "    return order\n"
        "```"
    ),
    (
        "```python\n"
        "import random\n"
        "import time\n"
        "from collections.abc import Callable\n\n"
        "def retry_with_jitter[T](fn: Callable[[], T], attempts: int = 4, base_delay: float = 0.05) -> T:\n"
        "    last_err: Exception | None = None\n"
        "    for step in range(attempts):\n"
        "        try:\n"
        "            return fn()\n"
        "        except TimeoutError as exc:\n"
        "            last_err = exc\n"
        "            if step + 1 < attempts:\n"
        "                time.sleep(base_delay * (2 ** step) * random.uniform(0.8, 1.2))\n"
        "    assert last_err is not None\n"
        "    raise last_err\n"
        "```"
    ),
    # --- 25..32: Structured JSON, Tool-Use, and Instruction Dialogues ---
    (
        "User: Check current wind conditions at Zurich Airport and list afternoon departures to Lisbon.\n"
        'Assistant: {"tool_calls": ['
        '{"name": "get_airport_metar", "arguments": {"icao": "LSZH", "units": "metric"}}, '
        '{"name": "search_flights", "arguments": {"origin": "ZRH", "destination": "LIS", '
        '"departure_window": ["12:00", "18:00"], "direct_only": true}}'
        "]}\n"
        'Tool: {"LSZH": {"wind_kt": 11, "visibility_km": 10}, "flights": [{"code": "TP931", "dep": "14:25"}]}\n'
        "Assistant: Zurich Airport (LSZH) reports 11-knot winds and 10 km visibility. Direct afternoon "
        "service to Lisbon departs on flight TP931 at 14:25."
    ),
    (
        "Instruction: Extract a validated JSON discharge summary strictly adhering to keys "
        "`patient_age`, `diagnosis`, `medications`, and `follow_up_days`.\n"
        "Input: 64-year-old inpatient treated for community-acquired pneumonia; discharged stable "
        "on oral amoxicillin-clavulanate 875/125 mg twice daily for 5 days with pulmonology "
        "review in 14 days.\n"
        "Output: {\n"
        '  "patient_age": 64,\n'
        '  "diagnosis": "community-acquired pneumonia",\n'
        '  "medications": [{"drug": "amoxicillin-clavulanate", "dose": "875/125 mg", "frequency": "BID", "days": 5}],\n'
        '  "follow_up_days": 14\n'
        "}"
    ),
    (
        "User: Two worker threads occasionally deadlock when transferring balances between accounts A and B.\n"
        "Assistant: Deadlock occurs when Thread 1 locks account A then waits for account B while "
        "Thread 2 locks account B then waits for account A (circular wait). Enforce a total global "
        "lock-acquisition order sorted by unique `account_id`: always acquire `min(id_a, id_b)` "
        "before `max(id_a, id_b)`, and guard against `id_a == id_b` before locking."
    ),
    (
        "Request: POST /v1/invoices/inv_8841/capture\n"
        'Headers: {"Idempotency-Key": "9f1c2e7b-41a0-4c19-8a3f-7102c5b8e110"}\n'
        "Response (HTTP 409 Conflict):\n"
        "{\n"
        '  "error": {\n'
        '    "code": "idempotency_payload_mismatch",\n'
        '    "message": "Idempotency-Key was already used with a different capture amount.",\n'
        '    "invoice_id": "inv_8841",\n'
        '    "retryable": false\n'
        "  }\n"
        "}"
    ),
    (
        "Instruction: Return a JSON milestone plan under a 10-day budget where database schema "
        "migration precedes API integration and load testing takes at least 2 days.\n"
        "Output: {\n"
        '  "total_days": 9,\n'
        '  "milestones": [\n'
        '    {"id": "M1", "task": "schema_migration", "duration_days": 3, "depends_on": []},\n'
        '    {"id": "M2", "task": "api_integration", "duration_days": 4, "depends_on": ["M1"]},\n'
        '    {"id": "M3", "task": "load_testing", "duration_days": 2, "depends_on": ["M2"]}\n'
        "  ]\n"
        "}"
    ),
    (
        "Instruction: Provide structured translations and morphological notes for 'The bridge withstood the storm.'\n"
        "Output: {\n"
        '  "source_en": "The bridge withstood the storm.",\n'
        '  "translations": {\n'
        '    "tr": "Köprü fırtınaya dayandı.",\n'
        '    "de": "Die Brücke hielt dem Sturm stand.",\n'
        '    "fr": "Le pont a résisté à la tempête."\n'
        "  },\n"
        "  \"notes\": \"Turkish uses dative case (-ya) on 'fırtına' governed by the verb 'dayanmak'.\"\n"
        "}"
    ),
    (
        "Instruction: Triage the authentication alert and emit a structured incident JSON record.\n"
        "Alert: 42 failed SSH publickey attempts followed by accepted sudo session from anomalous ASN 64512 on host db-replica-03.\n"
        "Output: {\n"
        '  "host": "db-replica-03",\n'
        '  "severity": "high",\n'
        '  "mitre_tactic": "TA0001_initial_access",\n'
        '  "recommended_actions": ["isolate_host_network", "revoke_ephemeral_ssh_keys", "snapshot_auditd_logs"]\n'
        "}"
    ),
    (
        "User: Validate this nightly ETL DAG specification and confirm whether retries preserve partition atomicity.\n"
        'Spec: {"dag_id": "billing_rollup_v2", "schedule": "0 2 * * *", "write_mode": "overwrite_partition", '
        '"partition_key": "dt", "max_retries": 2}\n'
        'Assistant: Because `write_mode` is `overwrite_partition` scoped strictly to `partition_key: "dt"`, '
        "re-running a failed task replaces the staging partition atomically without duplicating rows in adjacent dates."
    ),
)


def _resolve_pad_token_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    return int(pad_id)


def _encode_single_text(tokenizer: Any, text: str, max_length: int) -> list[int]:
    if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        try:
            raw_ids = tokenizer.encode(text, add_special_tokens=True)
        except TypeError:
            raw_ids = tokenizer.encode(text)
        ids = [int(x) for x in raw_ids][:max_length]
    elif callable(tokenizer):
        encoded = tokenizer(text, truncation=True, max_length=max_length)
        if isinstance(encoded, dict) or hasattr(encoded, "__getitem__"):
            seq = encoded["input_ids"]
            if isinstance(seq, torch.Tensor):
                seq = seq.view(-1).tolist()
            elif seq and isinstance(seq[0], list):
                seq = seq[0]
            ids = [int(x) for x in seq][:max_length]
        else:
            raise TypeError(f"Unsupported callable tokenizer output: {type(encoded)}")
    else:
        raise TypeError(
            f"tokenizer must implement `.encode(text)` or `__call__(text)`, got {type(tokenizer)}"
        )

    if len(ids) < 2:
        eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
        while len(ids) < 2:
            ids.append(eos_id)
    return ids


def build_anchor_batches(
    tokenizer: Any,
    batch_size: int = 8,
    max_length: int = 192,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize all 32 universal prior anchors into causal-LM batches (`len == 4` at `batch_size=8`)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2 for causal LM loss, got {max_length}")

    pad_id = _resolve_pad_token_id(tokenizer)
    encoded_all = [
        _encode_single_text(tokenizer, text, max_length=max_length)
        for text in UNIVERSAL_PRIOR_ANCHORS
    ]

    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(encoded_all), batch_size):
        chunk = encoded_all[start : start + batch_size]
        seq_len = max(len(seq) for seq in chunk)
        bsz = len(chunk)

        input_ids = torch.full((bsz, seq_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
        labels = torch.full((bsz, seq_len), -100, dtype=torch.long)

        for row_idx, seq in enumerate(chunk):
            n = len(seq)
            seq_t = torch.tensor(seq, dtype=torch.long)
            input_ids[row_idx, :n] = seq_t
            attention_mask[row_idx, :n] = 1
            labels[row_idx, :n] = seq_t

        batches.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )
    return batches


def _infer_model_device(model: nn.Module) -> torch.device:
    fallback_dev: torch.device | None = None
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
        if fallback_dev is None and p.device.type != "meta":
            fallback_dev = p.device
    for b in model.buffers():
        if b.device.type == "cuda":
            return b.device
        if fallback_dev is None and b.device.type != "meta":
            fallback_dev = b.device
    if fallback_dev is not None:
        return fallback_dev
    dev_attr = getattr(model, "device", None)
    if isinstance(dev_attr, torch.device) and dev_attr.type != "meta":
        return dev_attr
    if isinstance(dev_attr, str) and dev_attr != "meta":
        return torch.device(dev_attr)
    return torch.device("cpu")


def _unwrap_forward_target(model: nn.Module) -> nn.Module:
    cur = model
    while (
        hasattr(cur, "base_model")
        and isinstance(cur.base_model, nn.Module)
        and cur.base_model is not cur
    ):
        cur = cur.base_model
    return cur


def default_causal_lm_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute causal cross-entropy loss across HuggingFace and custom CausalLM modules."""
    if "input_ids" not in batch:
        raise KeyError("batch must contain 'input_ids'")

    device = _infer_model_device(model)
    input_ids = batch["input_ids"].to(device)
    attention_mask = (
        batch["attention_mask"].to(device) if batch.get("attention_mask") is not None else None
    )
    labels = batch["labels"].to(device) if batch.get("labels") is not None else None

    if labels is None:
        labels = input_ids.clone()
        if attention_mask is not None:
            labels = labels.masked_fill(attention_mask == 0, -100)

    target_mod = _unwrap_forward_target(model)
    lm_head_mod = getattr(target_mod, "lm_head", None)
    lm_head_w = getattr(lm_head_mod, "weight", None)
    if isinstance(lm_head_w, torch.Tensor) and lm_head_w.device != labels.device:
        labels = labels.to(lm_head_w.device)
    sig = inspect.signature(target_mod.forward)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    call_kwargs: dict[str, Any] = {}
    if accepts_kwargs or "attention_mask" in params:
        if attention_mask is not None:
            call_kwargs["attention_mask"] = attention_mask
    if accepts_kwargs or "labels" in params:
        call_kwargs["labels"] = labels

    if accepts_kwargs or "input_ids" in params:
        outputs = model(input_ids=input_ids, **call_kwargs)
    else:
        outputs = model(input_ids, **call_kwargs)

    loss_val = getattr(outputs, "loss", None)
    if isinstance(loss_val, torch.Tensor):
        return loss_val
    if isinstance(outputs, dict) and isinstance(outputs.get("loss"), torch.Tensor):
        return outputs["loss"]

    logits: torch.Tensor | None = None
    if isinstance(outputs, torch.Tensor):
        logits = outputs
    elif hasattr(outputs, "logits") and isinstance(outputs.logits, torch.Tensor):
        logits = outputs.logits
    elif isinstance(outputs, dict) and isinstance(outputs.get("logits"), torch.Tensor):
        logits = outputs["logits"]
    elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        first = outputs[0]
        if isinstance(first, torch.Tensor) and first.ndim == 0:
            return first
        if isinstance(first, torch.Tensor):
            logits = first

    if logits is None:
        raise TypeError(
            f"Could not extract `.loss` or `.logits` tensor from model output of type {type(outputs)}"
        )

    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = labels[..., 1:].to(shift_logits.device).contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )
