"""Stage 3.4 (H9): 4-Stage Sequential Continual Enterprise LLM Merging & Forgetting Benchmark.

Evaluates sequential zero-replay multi-domain adaptation and weight merging (T1 -> T2 -> T3 -> T4):
  - Stage 1 (`t1_sql`): Enterprise Data-Warehouse Text-to-SQL (`dw_aurora` multi-table schema)
  - Stage 2 (`t2_clinical`): Clinical Formulary & Renal Dosing Triage (`St-Ellis-Rx` protocol)
  - Stage 3 (`t3_tool_api`): Cloud Orchestration Typed Tool-Calling JSON (`vortex_ops_v2` API)
  - Stage 4 (`t4_titan`): Compositional Symbolic Modular Reasoning (`Titan-23` CoT)

After each stage t in {1, 2, 3, 4}, the learned adapter is **merged and unloaded** directly into
the model weights (`W^(t) <- W^(t-1) + dW^(t)`), and the single merged model is evaluated with
zero replay across:
  1. All 4 domain test splits (yielding the full 4x4 continual accuracy matrix A[t, s], final
     average accuracy AvgAcc_4, and Backward Transfer BWT = mean_{s<4}(A[4, s] - A[s, s])),
  2. Held-out 2-step standard decimal arithmetic (`MathRet`),
  3. Held-out `WikiText-2` general-English perplexity (`WikiPPL`).

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, Phys. Rev. E 60(6), 7600-7603 (1999).
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fractal_peft.continual import PorousObstacleRegistry
from fractal_peft.hf import FractalPeftConfig, get_fractal_peft_model
from fractal_peft.hf.anchors import build_anchor_batches, default_causal_lm_loss
from fractal_peft.quant import (
    NF4QuantizedLinear,
    compute_streamed_tile_fisher,
    fast_nf4_eval_cache,
    quantize_model_nf4,
)
from fractal_peft.tasks.llm import (
    SPLIT_SEED,
    _greedy_generate_batch,
    build_titan31_splits,
    evaluate_retention_metrics,
    temporary_gpu_lm_head,
)
from fractal_peft.tasks.public_benchmarks import (
    GSM8KItem,
    MMLUItem,
    evaluate_gsm8k_accuracy,
    evaluate_mmlu_accuracy,
)

STAGE_ORDER: tuple[str, ...] = ("t1_sql", "t2_clinical", "t3_tool_api", "t4_titan")

STAGE_ORDER_8: tuple[str, ...] = (
    "t1_sql",
    "t2_clinical",
    "t3_tool_api",
    "t4_titan",
    "t5_cypher_graph",
    "t6_sec_firewall",
    "t7_k8s_manifest",
    "t8_promql_telemetry",
)

DOMAIN_MAX_NEW_TOKENS: dict[str, int] = {
    "t1_sql": 144,
    "t2_clinical": 64,
    "t3_tool_api": 64,
    "t4_titan": 104,
    "t5_cypher_graph": 104,
    "t6_sec_firewall": 72,
    "t7_k8s_manifest": 96,
    "t8_promql_telemetry": 88,
}


@dataclass(frozen=True)
class ContinualExample:
    """Supervised prompt-completion example with deterministic ground-truth answer key."""

    domain: str
    prompt: str
    completion: str
    expected_key: str


# ---------------------------------------------------------------------------
# Domain 1: Enterprise Data-Warehouse Text-to-SQL (`t1_sql`)
# ---------------------------------------------------------------------------

_SQL_METRICS: tuple[tuple[str, str, str], ...] = (
    ("net revenue", "SUM", "l.net_cents"),
    ("average invoice", "AVG", "l.net_cents"),
    ("maximum surcharge", "MAX", "l.tax_cents"),
    ("total units shipped", "SUM", "m.qty_units"),
    ("minimum transit hours", "MIN", "m.transit_hrs"),
    ("order count", "COUNT", "l.ord_uid"),
)

_SQL_TIERS: tuple[str, ...] = ("PLATINUM", "GOLD", "SILVER", "ENTERPRISE", "PUBLIC_SECTOR")
_SQL_ZONES: tuple[str, ...] = ("EMEA", "NA_EAST", "NA_WEST", "APAC", "LATAM", "NORDICS")
_SQL_GROUPS: tuple[tuple[str, str], ...] = (
    ("carrier", "m.carrier_code"),
    ("warehouse hub", "m.hub_id"),
    ("fiscal quarter", "l.fiscal_qtr"),
    ("payment rail", "l.pay_rail"),
    ("account segment", "l.seg_code"),
)
_SQL_FILTERS: tuple[tuple[str, str], ...] = (
    ("excluding voided rows", "l.is_void = 0"),
    ("restricted to settled ledgers", "l.settled_flag = 1"),
    ("for hazmat cleared shipments", "m.hazmat_ok = 1"),
    ("where customs hold is false", "m.customs_hold = 0"),
)


def _build_sql_pool() -> list[ContinualExample]:
    pool: list[ContinualExample] = []
    for m_label, agg_fn, col_expr in _SQL_METRICS:
        for tier in _SQL_TIERS:
            for zone in _SQL_ZONES:
                for g_label, g_col in _SQL_GROUPS:
                    for f_label, f_sql in _SQL_FILTERS:
                        prompt = (
                            "Warehouse: dw_aurora\n"
                            f"Request: Compute {m_label} for tier {tier} in zone {zone} "
                            f"{f_label}, grouped by {g_label}.\n"
                            "SQL:"
                        )
                        sql = (
                            f"SELECT {g_col}, {agg_fn}({col_expr}) "
                            "FROM dw_aurora.acct_ledger AS l "
                            "JOIN dw_aurora.ship_manifest AS m ON l.ord_uid = m.ord_uid "
                            f"WHERE l.tier = '{tier}' AND m.zone = '{zone}' AND {f_sql} "
                            f"GROUP BY {g_col} ORDER BY {g_col};"
                        )
                        pool.append(
                            ContinualExample(
                                domain="t1_sql",
                                prompt=prompt,
                                completion=" " + sql,
                                expected_key=sql,
                            )
                        )
    return pool  # 6 * 5 * 6 * 5 * 4 = 3,600 unique compositional SQL queries


# ---------------------------------------------------------------------------
# Domain 2: Clinical Formulary & Renal Triage Protocol (`t2_clinical`)
# ---------------------------------------------------------------------------

_CLIN_SYNDROMES: tuple[tuple[str, str, int, str], ...] = (
    ("bacteremia_gneg", "CEFEPIME_IV", 2000, "ALP_CREAT_Q24"),
    ("pneumonia_icu", "MEROPENEM_IV", 1000, "LACTATE_WBC_Q12"),
    ("endocarditis_staph", "DAPTOMYCIN_IV", 600, "CPK_TROUGH_Q24"),
    ("pyelonephritis_comp", "ERTAPENEM_IV", 1000, "BMP_URINE_Q24"),
    ("meningitis_emp", "CEFTRIAXONE_IV", 2000, "CSF_NEURO_Q12"),
    ("intra_abdom_sepsis", "PIPTAZO_IV", 4500, "COAG_LFT_Q12"),
)
_CLIN_ALT_ALLERGY: dict[str, tuple[str, int]] = {
    "CEFEPIME_IV": ("AZTREONAM_IV", 2000),
    "MEROPENEM_IV": ("AZTREONAM_IV", 1500),
    "DAPTOMYCIN_IV": ("LINEZOLID_IV", 600),
    "ERTAPENEM_IV": ("LEVOFLOX_IV", 750),
    "CEFTRIAXONE_IV": ("MOXIFLOX_IV", 400),
    "PIPTAZO_IV": ("CIPRO_METRO_IV", 1000),
}
_CLIN_EGFR: tuple[tuple[str, float, str], ...] = (
    ("stage1_ge90", 1.0, "ROUTINE_WARD"),
    ("stage2_60_89", 1.0, "ROUTINE_WARD"),
    ("stage3a_45_59", 0.5, "PHARM_REVIEW"),
    ("stage3b_30_44", 0.5, "NEPHRO_CONSULT"),
    ("stage4_15_29", 0.25, "ICU_TDM_LOCK"),
)
_CLIN_LACTATE: tuple[tuple[str, bool], ...] = (
    ("lactate_1.2", False),
    ("lactate_1.9", False),
    ("lactate_2.8", True),
    ("lactate_3.6", True),
    ("lactate_4.5", True),
)
_CLIN_WEIGHT_BANDS: tuple[tuple[str, int], ...] = (
    ("wt_55kg", 0),
    ("wt_70kg", 0),
    ("wt_85kg", 0),
    ("wt_105kg", 250),
    ("wt_120kg", 250),
    ("wt_135kg", 500),
)


def _build_clinical_pool() -> list[ContinualExample]:
    pool: list[ContinualExample] = []
    for syn_name, base_drug, base_mg, mon_code in _CLIN_SYNDROMES:
        for allergy in ("beta_lactam_none", "beta_lactam_severe"):
            for egfr_tag, dose_mult, esc_base in _CLIN_EGFR:
                for lac_tag, is_shock in _CLIN_LACTATE:
                    for wt_tag, wt_bonus in _CLIN_WEIGHT_BANDS:
                        if allergy == "beta_lactam_severe":
                            drug, start_mg = _CLIN_ALT_ALLERGY[base_drug]
                        else:
                            drug, start_mg = base_drug, base_mg
                        adj_mg = int(round((start_mg + wt_bonus) * dose_mult))
                        esc = "SEPSIS_RAPID_TEAM" if is_shock else esc_base
                        order = (
                            f"RX={drug} | MG_Q12H={adj_mg} | MONITOR={mon_code} | ESCALATE={esc}"
                        )
                        prompt = (
                            "Protocol: St-Ellis-Rx-v4\n"
                            f"Case: syndrome={syn_name}, allergy={allergy}, "
                            f"renal={egfr_tag}, {lac_tag}, {wt_tag}.\n"
                            "Order:"
                        )
                        pool.append(
                            ContinualExample(
                                domain="t2_clinical",
                                prompt=prompt,
                                completion=" " + order,
                                expected_key=order,
                            )
                        )
    return pool  # 6 * 2 * 5 * 5 * 6 = 1,800 unique clinical triage cases


# ---------------------------------------------------------------------------
# Domain 3: Cloud Orchestration Typed Tool-Calling JSON (`t3_tool_api`)
# ---------------------------------------------------------------------------

_TOOL_SPECS: tuple[tuple[str, str, str, int], ...] = (
    ("scale shard replicas", "vortex.scale_shard", "replicas", 45),
    ("rotate kms envelope key", "vortex.rotate_kms_key", "grace_min", 90),
    ("quarantine anomalous pod", "vortex.quarantine_pod", "drain_sec", 30),
    ("replay kafka consumer offset", "vortex.replay_kafka_offset", "lookback_min", 120),
    ("snapshot persistent volume", "vortex.snapshot_volume", "retention_days", 180),
    ("shift canary traffic weight", "vortex.set_canary_weight", "pct_weight", 60),
)
_TOOL_CLUSTERS: tuple[str, ...] = (
    "prod-eu-central",
    "prod-us-east",
    "prod-ap-south",
    "stage-core",
    "gov-isolated",
)
_TOOL_SERVICES: tuple[str, ...] = (
    "billing-engine",
    "auth-gateway",
    "risk-scorer",
    "search-indexer",
    "telemetry-sink",
    "ledger-writer",
)
_TOOL_VALUES: tuple[int, ...] = (4, 8, 12, 16, 24, 30, 48, 64, 75, 96)


def _build_tool_pool() -> list[ContinualExample]:
    pool: list[ContinualExample] = []
    for verb, fn_name, arg_key, base_sla in _TOOL_SPECS:
        for cluster in _TOOL_CLUSTERS:
            for svc in _TOOL_SERVICES:
                for val in _TOOL_VALUES:
                    is_prod = cluster.startswith("prod-") or cluster.startswith("gov-")
                    sla = base_sla if is_prod else base_sla * 2
                    audit = "STRICT" if is_prod else "STANDARD"
                    payload = json.dumps(
                        {
                            "call": fn_name,
                            "cluster": cluster,
                            "service": svc,
                            arg_key: val,
                            "audit": audit,
                            "sla_sec": sla,
                        },
                        separators=(",", ":"),
                    )
                    prompt = (
                        "API: vortex_ops_v2\n"
                        f"Intent: Please {verb} for service {svc} on cluster {cluster} "
                        f"with value {val}.\n"
                        "JSON:"
                    )
                    pool.append(
                        ContinualExample(
                            domain="t3_tool_api",
                            prompt=prompt,
                            completion=" " + payload,
                            expected_key=payload,
                        )
                    )
    return pool  # 6 * 5 * 6 * 10 = 1,800 unique tool calls


# ---------------------------------------------------------------------------
# Domain 4: Compositional Symbolic Protocol (`t4_titan`)
# ---------------------------------------------------------------------------


def _build_titan_continual_splits(
    train_count: int,
    val_count: int,
    test_count: int,
    seed: int,
) -> dict[str, list[ContinualExample]]:
    per_tr = max(4, math.ceil(train_count / 12))
    per_va = max(2, math.ceil(val_count / 12))
    per_te = max(4, math.ceil(test_count / 12))
    raw = build_titan31_splits(
        train_per_template=per_tr,
        val_per_template=per_va,
        test_per_template=per_te,
        seed=seed,
    )
    out: dict[str, list[ContinualExample]] = {}
    for split_name, limit in (("train", train_count), ("val", val_count), ("test", test_count)):
        out[split_name] = [
            ContinualExample(
                domain="t4_titan",
                prompt=ex.prompt,
                completion=ex.completion,
                expected_key=str(ex.final_val),
            )
            for ex in raw[split_name][:limit]
        ]
    return out


# ---------------------------------------------------------------------------
# Domain 5: Neo4j Cypher Knowledge-Graph Query (`t5_cypher_graph`)
# ---------------------------------------------------------------------------

_CYPHER_PATTERNS: tuple[tuple[str, str, str, str], ...] = (
    ("service dependencies", "SvcNode", "DEPENDS_ON", "PkgNode"),
    ("identity bindings", "AcctNode", "BOUND_TO", "RoleNode"),
    ("shipment routes", "HubNode", "DISPATCHES", "DockNode"),
    ("alert escalations", "AlertNode", "ROUTES_TO", "TeamNode"),
    ("invoice lineages", "BillNode", "SETTLED_BY", "RailNode"),
)
_CYPHER_REGIONS: tuple[str, ...] = ("eu_west", "eu_cent", "us_east", "us_west", "ap_ne", "sa_east")
_CYPHER_STATUSES: tuple[str, ...] = (
    "ACTIVE",
    "DEGRADED",
    "CANARY",
    "ARCHIVED",
    "VERIFIED",
    "LOCKED",
)
_CYPHER_WEIGHTS: tuple[int, ...] = (10, 25, 40, 65, 80)
_CYPHER_LIMITS: tuple[int, ...] = (15, 50)


def _build_cypher_pool() -> list[ContinualExample]:
    pool: list[ContinualExample] = []
    for task_label, src_lbl, rel_type, dst_lbl in _CYPHER_PATTERNS:
        for region in _CYPHER_REGIONS:
            for status in _CYPHER_STATUSES:
                for min_wt in _CYPHER_WEIGHTS:
                    for lim in _CYPHER_LIMITS:
                        query = (
                            f"MATCH (a:{src_lbl})-[r:{rel_type}]->(b:{dst_lbl}) "
                            f"WHERE a.region_code = '{region}' AND b.state_tag = '{status}' "
                            f"AND r.hop_wt >= {min_wt} "
                            f"RETURN b.node_uid, r.hop_wt ORDER BY r.hop_wt DESC LIMIT {lim};"
                        )
                        prompt = (
                            "GraphDB: meridian_kg_v3\n"
                            f"Task: Fetch {task_label} in region {region} with status {status}, "
                            f"minimum hop weight {min_wt}, limit {lim}.\n"
                            "Cypher:"
                        )
                        pool.append(
                            ContinualExample(
                                domain="t5_cypher_graph",
                                prompt=prompt,
                                completion=" " + query,
                                expected_key=query,
                            )
                        )
    return pool  # 5 * 6 * 6 * 5 * 2 = 1,800 unique Cypher queries


# ---------------------------------------------------------------------------
# Domain 6: Zero-Trust Firewall Policy Synthesis (`t6_sec_firewall`)
# ---------------------------------------------------------------------------

_FW_PROFILES: tuple[tuple[str, str, int, str], ...] = (
    ("grpc_mesh", "INGRESS", 9095, "TCP"),
    ("quic_edge", "INGRESS", 8443, "UDP"),
    ("vault_sync", "EGRESS", 8201, "TCP"),
    ("syslog_tls", "EGRESS", 6514, "TCP"),
    ("ntp_signed", "EGRESS", 4123, "UDP"),
    ("db_replica", "INTERNAL", 5439, "TCP"),
)
_FW_ZONES: tuple[str, ...] = ("dmz_pub", "core_fin", "pci_encl", "ml_fleet", "soc_mgmt")
_FW_TIERS: tuple[str, ...] = ("p0_crit", "p1_high", "p2_norm", "p3_low", "p4_dev", "p5_lab")
_FW_VERDICTS: tuple[tuple[str, str], ...] = (
    ("permit", "ALLOW"),
    ("block", "DENY"),
    ("drop_silent", "DROP"),
    ("quarantine", "ISOLATE"),
    ("inspect", "MIRROR"),
)
_FW_ENVS: tuple[str, ...] = ("prod", "stage")


def _build_firewall_pool() -> list[ContinualExample]:
    pool: list[ContinualExample] = []
    for prof_name, direction, port, proto in _FW_PROFILES:
        for zone in _FW_ZONES:
            for tier in _FW_TIERS:
                for req_verb, act_code in _FW_VERDICTS:
                    for env in _FW_ENVS:
                        is_strict = env == "prod" or zone in ("core_fin", "pci_encl")
                        audit_mode = "IMMUTABLE" if is_strict else "ROTATED"
                        ttl_sec = 300 if tier in ("p0_crit", "p1_high") else 900
                        rule = (
                            f"ACT={act_code} | DIR={direction} | ZONE={zone} | "
                            f"PORT={port}/{proto} | AUDIT={audit_mode} | TTL={ttl_sec}s"
                        )
                        prompt = (
                            "Policy: aegis_fw_v5\n"
                            f"Request: {req_verb} profile={prof_name}, zone={zone}, "
                            f"tier={tier}, env={env}.\n"
                            "Rule:"
                        )
                        pool.append(
                            ContinualExample(
                                domain="t6_sec_firewall",
                                prompt=prompt,
                                completion=" " + rule,
                                expected_key=rule,
                            )
                        )
    return pool  # 6 * 5 * 6 * 5 * 2 = 1,800 unique firewall rules


# ---------------------------------------------------------------------------
# Domain 7: Kubernetes Workload Patch Manifest (`t7_k8s_manifest`)
# ---------------------------------------------------------------------------

_K8S_WORKLOADS: tuple[tuple[str, str, int, int], ...] = (
    ("order-api", "Deployment", 500, 1024),
    ("fraud-worker", "StatefulSet", 1000, 2048),
    ("ingest-daemon", "DaemonSet", 250, 512),
    ("batch-reconcile", "CronJob", 750, 1536),
    ("vector-shard", "StatefulSet", 2000, 4096),
    ("edge-proxy", "Deployment", 300, 640),
)
_K8S_NAMESPACES: tuple[str, ...] = (
    "ns-paycore",
    "ns-riskml",
    "ns-observ",
    "ns-search",
    "ns-ledger",
)
_K8S_REPLICAS: tuple[int, ...] = (2, 3, 4, 6, 8, 12)
_K8S_PROFILES: tuple[tuple[str, int, str], ...] = (
    ("burst_1x", 1, "RollingUpdate"),
    ("burst_2x", 2, "RollingUpdate"),
    ("strict_ha", 1, "BlueGreen"),
    ("drain_safe", 0, "Canary10"),
    ("cost_trim", 1, "Recreate"),
)
_K8S_REGIONS: tuple[str, ...] = ("eu", "us")


def _build_k8s_pool() -> list[ContinualExample]:
    pool: list[ContinualExample] = []
    for wl_name, kind, base_cpu, base_mem in _K8S_WORKLOADS:
        for ns in _K8S_NAMESPACES:
            for reps in _K8S_REPLICAS:
                for prof_tag, surge_delta, strat in _K8S_PROFILES:
                    for reg in _K8S_REGIONS:
                        cpu_m = base_cpu if reg == "eu" else base_cpu + 250
                        mem_mi = base_mem if reg == "eu" else base_mem + 256
                        spec = (
                            f"kind={kind};ns={ns};name={wl_name}-{reg};rep={reps};"
                            f"cpu={cpu_m}m;mem={mem_mi}Mi;strat={strat};surge={surge_delta}"
                        )
                        prompt = (
                            "ClusterSpec: helios_k8s_v2\n"
                            f"Change: Update workload {wl_name} in namespace {ns}, "
                            f"replicas={reps}, profile={prof_tag}, region={reg}.\n"
                            "Patch:"
                        )
                        pool.append(
                            ContinualExample(
                                domain="t7_k8s_manifest",
                                prompt=prompt,
                                completion=" " + spec,
                                expected_key=spec,
                            )
                        )
    return pool  # 6 * 5 * 6 * 5 * 2 = 1,800 unique k8s manifest patches


# ---------------------------------------------------------------------------
# Domain 8: Observability PromQL Alert Expression (`t8_promql_telemetry`)
# ---------------------------------------------------------------------------

_PROM_METRICS: tuple[tuple[str, str, str], ...] = (
    ("error ratio", "sum", "stratos_http_err_total"),
    ("request burn", "avg", "stratos_rpc_req_total"),
    ("queue depth", "max", "stratos_mq_backlog_total"),
    ("retry rate", "sum", "stratos_grpc_retry_total"),
    ("cache misses", "avg", "stratos_kv_miss_total"),
    ("drop count", "min", "stratos_pkt_drop_total"),
)
_PROM_ENVS: tuple[str, ...] = ("prod_eu", "prod_us", "prod_ap", "stage_eu", "gov_fed")
_PROM_SVCS: tuple[str, ...] = ("checkout", "identity", "pricing", "gateway", "indexer", "audit")
_PROM_WINDOWS: tuple[str, ...] = ("1m", "3m", "5m", "15m", "30m")
_PROM_THRESHOLDS: tuple[tuple[str, str], ...] = (
    ("exceeds 0.05", "> 0.05"),
    ("exceeds 0.20", "> 0.20"),
)


def _build_promql_pool() -> list[ContinualExample]:
    pool: list[ContinualExample] = []
    for m_label, agg, metric_name in _PROM_METRICS:
        for env in _PROM_ENVS:
            for svc in _PROM_SVCS:
                for win in _PROM_WINDOWS:
                    for thr_text, thr_expr in _PROM_THRESHOLDS:
                        expr = (
                            f'{agg}(rate({metric_name}{{env="{env}",svc="{svc}"}}[{win}])) '
                            f"{thr_expr}"
                        )
                        prompt = (
                            "Telemetry: stratos_prom_v4\n"
                            f"Alert: Trigger when {m_label} for service {svc} in {env} "
                            f"over window {win} {thr_text}.\n"
                            "PromQL:"
                        )
                        pool.append(
                            ContinualExample(
                                domain="t8_promql_telemetry",
                                prompt=prompt,
                                completion=" " + expr,
                                expected_key=expr,
                            )
                        )
    return pool  # 6 * 5 * 6 * 5 * 2 = 1,800 unique PromQL alert expressions


def build_continual_domain_splits(
    train_per_domain: int = 240,
    val_per_domain: int = 48,
    test_per_domain: int = 96,
    seed: int = SPLIT_SEED,
    stages: tuple[str, ...] = STAGE_ORDER,
) -> dict[str, dict[str, list[ContinualExample]]]:
    """Build strictly disjoint train/val/test splits for the requested continual domains."""
    builders = {
        "t1_sql": _build_sql_pool,
        "t2_clinical": _build_clinical_pool,
        "t3_tool_api": _build_tool_pool,
        "t5_cypher_graph": _build_cypher_pool,
        "t6_sec_firewall": _build_firewall_pool,
        "t7_k8s_manifest": _build_k8s_pool,
        "t8_promql_telemetry": _build_promql_pool,
    }
    seed_offsets = {
        "t1_sql": 1009 * 1,
        "t2_clinical": 1009 * 2,
        "t3_tool_api": 1009 * 3,
        "t5_cypher_graph": 1009 * 5,
        "t6_sec_firewall": 1009 * 6,
        "t7_k8s_manifest": 1009 * 7,
        "t8_promql_telemetry": 1009 * 8,
    }
    all_splits: dict[str, dict[str, list[ContinualExample]]] = {}
    needed = train_per_domain + val_per_domain + test_per_domain

    for d_name in stages:
        if d_name == "t4_titan":
            all_splits["t4_titan"] = _build_titan_continual_splits(
                train_count=train_per_domain,
                val_count=val_per_domain,
                test_count=test_per_domain,
                seed=seed + 4004,
            )
            continue
        if d_name not in builders:
            raise ValueError(f"Unknown continual domain: {d_name!r}")
        pool = builders[d_name]()
        if needed > len(pool):
            raise ValueError(f"{d_name} requested {needed} > pool size {len(pool)}")
        rng = np.random.default_rng(seed + seed_offsets[d_name])
        idx = rng.permutation(len(pool))[:needed]
        tr = [pool[int(i)] for i in idx[:train_per_domain]]
        va = [pool[int(i)] for i in idx[train_per_domain : train_per_domain + val_per_domain]]
        te = [pool[int(i)] for i in idx[train_per_domain + val_per_domain : needed]]

        tr_p = {x.prompt for x in tr}
        va_p = {x.prompt for x in va}
        te_p = {x.prompt for x in te}
        if (tr_p & va_p) or (tr_p & te_p) or (va_p & te_p):
            raise AssertionError(f"Data leakage detected in {d_name} splits!")
        all_splits[d_name] = {"train": tr, "val": va, "test": te}

    return all_splits


# ---------------------------------------------------------------------------
# Tokenization, Collating & Exact-Match Generation Evaluation
# ---------------------------------------------------------------------------


def tokenize_continual_supervised(
    examples: list[ContinualExample],
    tokenizer: Any,
    max_length: int = 224,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize prompt+completion while masking prompt tokens to -100 in `labels`."""
    eos_id = int(tokenizer.eos_token_id)
    tokenized: list[dict[str, torch.Tensor]] = []
    for ex in examples:
        p_ids = list(tokenizer.encode(ex.prompt, add_special_tokens=False))
        c_ids = list(tokenizer.encode(ex.completion, add_special_tokens=False)) + [eos_id]
        full_ids = (p_ids + c_ids)[:max_length]
        p_len = min(len(p_ids), len(full_ids))
        labels = [-100] * p_len + full_ids[p_len:]
        tokenized.append(
            {
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
        )
    return tokenized


def collate_continual_batch(
    items: list[dict[str, torch.Tensor]],
    pad_token_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(int(x["input_ids"].numel()) for x in items)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, item in enumerate(items):
        seq = item["input_ids"]
        lbl = item["labels"]
        n = int(seq.numel())
        input_ids[i, :n] = seq
        attention_mask[i, :n] = 1
        labels[i, :n] = lbl
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
    }


def _normalize_ws(text: str) -> str:
    return " ".join(text.strip().split())


_TITAN_FINAL_RE = re.compile(r"Final Answer:\s*(-?\d+)")


def _check_domain_prediction(domain: str, generated: str, expected_key: str) -> bool:
    first_line = generated.split("\n")[0].strip()
    if domain == "t4_titan":
        m = _TITAN_FINAL_RE.search(generated)
        if m is None:
            return False
        return m.group(1).strip() == expected_key.strip()
    if domain in ("t1_sql", "t5_cypher_graph"):
        semi = first_line.find(";")
        cand = first_line[: semi + 1] if semi >= 0 else first_line
        return _normalize_ws(cand) == _normalize_ws(expected_key)
    if domain == "t3_tool_api":
        end_brace = first_line.find("}")
        cand = first_line[: end_brace + 1] if end_brace >= 0 else first_line
        try:
            return json.loads(cand) == json.loads(expected_key)
        except Exception:
            return _normalize_ws(cand) == _normalize_ws(expected_key)
    # t2_clinical, t6_sec_firewall, t7_k8s_manifest, t8_promql_telemetry
    return _normalize_ws(first_line) == _normalize_ws(expected_key)


@torch.no_grad()
def evaluate_continual_domain(
    model: nn.Module,
    tokenizer: Any,
    examples: list[ContinualExample],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 72,
) -> float:
    """Batched KV-cached greedy autoregressive exact-match evaluation for any continual domain."""
    if not examples:
        return 0.0
    was_training = model.training
    model.eval()
    gen_model = (
        model.base_model
        if hasattr(model, "base_model") and hasattr(model.base_model, "generate")
        else model
    )
    correct = 0

    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        preds = _greedy_generate_batch(
            gen_model,
            [ex.prompt for ex in chunk],
            tokenizer,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        for ex, pred_str in zip(chunk, preds, strict=True):
            if _check_domain_prediction(ex.domain, pred_str, ex.expected_key):
                correct += 1

    if was_training:
        model.train()
    return float(correct) / float(len(examples))


# ---------------------------------------------------------------------------
# Base Snapshot & Sequential Continual Pipeline Runner (`H9`)
# ---------------------------------------------------------------------------


def snapshot_linear_weights_cpu(
    model: nn.Module,
    target_names: list[str],
) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    """Save clean CPU clones of target linear weights (or NF4 state) for bit-exact reset."""
    snap: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
    named = dict(model.named_modules())
    for name in target_names:
        mod = named[name]
        if isinstance(mod, NF4QuantizedLinear):
            snap[name] = (
                mod.packed_weight.detach().cpu().clone(),
                mod.absmax.detach().cpu().clone(),
            )
        elif isinstance(mod, nn.Linear):
            b = mod.bias.detach().cpu().clone() if mod.bias is not None else None
            snap[name] = (mod.weight.detach().cpu().clone(), b)
    return snap


def restore_linear_weights_from_cpu(
    model: nn.Module,
    snapshot: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    quantize_4bit: bool = False,
    nf4_blocksize: int = 64,
) -> None:
    """Restore `model` target modules in-place to the exact initial pretrained state."""
    for name, (w_cpu, aux_cpu) in snapshot.items():
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf = parts[-1]
        cur = getattr(parent, leaf)
        dev = next(
            (t.device for t in (*cur.parameters(), *cur.buffers())),
            next(
                (p.device for p in model.parameters() if p.device.type == "cuda"),
                torch.device("cpu"),
            ),
        )

        if (
            isinstance(cur, NF4QuantizedLinear)
            and aux_cpu is not None
            and w_cpu.dtype == torch.uint8
        ):
            cur.packed_weight.data.copy_(w_cpu.to(dev))
            cur.absmax.data.copy_(aux_cpu.to(dev))
        elif w_cpu.dtype == torch.uint8 and aux_cpu is not None:
            d_in = int(cur.in_features if hasattr(cur, "in_features") else cur.d_in)
            d_out = int(cur.out_features if hasattr(cur, "out_features") else cur.d_out)
            bias_t = getattr(cur, "bias", None)
            if bias_t is None and hasattr(cur, "base"):
                bias_t = getattr(cur.base, "bias", None)
            comp_dt = (
                cur.weight.dtype
                if isinstance(cur, nn.Linear)
                else getattr(cur, "compute_dtype", torch.bfloat16)
            )
            q_mod = NF4QuantizedLinear(
                in_features=d_in,
                out_features=d_out,
                packed_weight=w_cpu.to(dev),
                absmax=aux_cpu.to(dev),
                bias=bias_t,
                blocksize=int(w_cpu.shape[1]) * 2,
                compute_dtype=comp_dt,
            )
            if quantize_4bit:
                setattr(parent, leaf, q_mod)
            else:
                lin = q_mod.to_linear(dtype=comp_dt)
                lin.requires_grad_(False)
                setattr(parent, leaf, lin)
        elif isinstance(cur, nn.Linear) and w_cpu.dtype != torch.uint8:
            cur.weight.data.copy_(w_cpu.to(device=dev, dtype=cur.weight.dtype))
            if cur.bias is not None and aux_cpu is not None:
                cur.bias.data.copy_(aux_cpu.to(device=dev, dtype=cur.bias.dtype))
            if quantize_4bit:
                quantize_model_nf4(
                    model, [name], blocksize=nf4_blocksize, compute_dtype=cur.weight.dtype
                )
        else:
            # Rebuild nn.Linear from snapshot, then optionally NF4-quantize
            d_out, d_in = w_cpu.shape
            lin = nn.Linear(d_in, d_out, bias=(aux_cpu is not None), device=dev, dtype=w_cpu.dtype)
            lin.weight.data.copy_(w_cpu.to(dev))
            if aux_cpu is not None:
                lin.bias.data.copy_(aux_cpu.to(dev))
            lin.requires_grad_(False)
            setattr(parent, leaf, lin)
            if quantize_4bit:
                quantize_model_nf4(
                    model, [name], blocksize=nf4_blocksize, compute_dtype=w_cpu.dtype
                )


def run_sequential_continual_trajectory(
    model: nn.Module,
    tokenizer: Any,
    domain_splits: dict[str, dict[str, list[ContinualExample]]],
    wiki_paragraphs: list[str],
    std_math_items: list[tuple[str, int]],
    method: str,
    rank: int = 8,
    lora_rank: int = 1,
    lr: float = 1e-3,
    epochs_per_stage: int = 4,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    eval_batch_size: int = 16,
    quantize_4bit: bool = False,
    solidification_rate: float = 0.90,
    seed: int = 0,
    device: str = "cuda",
    stages: tuple[str, ...] = STAGE_ORDER,
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    mmlu_items: list[MMLUItem] | None = None,
    gsm8k_items: list[GSM8KItem] | None = None,
    gradient_checkpointing: bool = False,
    gsm8k_final_stage_only: bool = False,
    granularity: str = "block16",
    solidification_mode: str = "global",
    vein_hardness: float = 0.98,
    eval_seen_only_intermediate: bool = False,
    mmlu_every_n_stages: int = 1,
    refresh_depin_fisher: bool = False,
) -> dict[str, Any]:
    """Execute a full T1 -> T2 -> ... -> Tk sequential continual merge trajectory (zero replay)."""
    if granularity not in ("block16", "block8"):
        raise ValueError(
            f"Continual trajectory granularity must be block16 or block8, got {granularity!r}"
        )
    if solidification_mode not in ("global", "invaded"):
        raise ValueError(
            f"solidification_mode must be 'global' or 'invaded', got {solidification_mode!r}"
        )
    tile_b = 8 if granularity == "block8" else 16
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    pad_id = int(tokenizer.pad_token_id)
    t_start = time.perf_counter()

    # Initialize cumulative porous-media obstacle registry from Universal Prior Anchor Pack once
    uses_porous = method in (
        "hybrid_lora_cfisher",
        "depin_cfisher_ip",
        "contrastive_fisher_ip",
        "contrastive_fisher_topk",
    )
    registry: PorousObstacleRegistry | None = None

    # Resolve target names cleanly via temporary config probe
    probe_cfg = FractalPeftConfig(
        r=rank,
        method=method,
        granularity=granularity,
        lora_rank=lora_rank,
        target_modules=target_modules,
        quantize_4bit=quantize_4bit,
        seed=seed,
    )
    from fractal_peft.hf.model import _infer_model_compute_dtype, resolve_target_linear_names

    target_names = resolve_target_linear_names(
        model,
        target_modules=probe_cfg.target_modules,
        exclude_modules=probe_cfg.exclude_modules,
        require_block16=(tile_b == 16),
        min_block_size=tile_b,
    )
    if quantize_4bit:
        quantize_model_nf4(
            model,
            target_names,
            blocksize=probe_cfg.nf4_blocksize,
            compute_dtype=_infer_model_compute_dtype(model),
        )

    if uses_porous:
        anchor_bsz = 1 if gradient_checkpointing else 8
        anchor_batches = build_anchor_batches(tokenizer, batch_size=anchor_bsz, max_length=192)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prior_tile_fisher = compute_streamed_tile_fisher(
            model=model,
            target_names=target_names,
            batches=anchor_batches,
            loss_fn=default_causal_lm_loss,
            device=dev,
            num_batches=len(anchor_batches),
            block_size=tile_b,
        )
        registry = PorousObstacleRegistry()
        registry.initialize_from_prior(prior_tile_fisher, seed=seed)

    acc_matrix: list[list[float | None]] = []
    stage_records: list[dict[str, Any]] = []
    trainable_k_per_stage: list[int] = []
    seen_invaded_masks: dict[str, np.ndarray] = {}

    for stage_idx, domain in enumerate(stages):
        st_t0 = time.perf_counter()
        stage_seed = int(seed) * 100 + stage_idx * 17
        tok_train = tokenize_continual_supervised(domain_splits[domain]["train"], tokenizer)

        # Deterministic task calibration subset from current stage ONLY (zero replay!)
        cal_gen = torch.Generator(device="cpu").manual_seed(stage_seed + 71_003)
        n_tr = len(tok_train)
        eff_bsz = max(1, int(batch_size) * int(grad_accum_steps))
        n_cal = min(n_tr, min(32, max(4, 2 * eff_bsz)))
        cal_idx = torch.randperm(n_tr, generator=cal_gen)[:n_cal].tolist()
        if gradient_checkpointing:
            cal_micro = 1
            task_calib_batches = [
                collate_continual_batch(
                    [tok_train[i] for i in cal_idx[s : s + cal_micro]], pad_id, dev
                )
                for s in range(0, len(cal_idx), cal_micro)
            ]
        else:
            half = max(1, n_cal // 2)
            task_calib_batches = [
                collate_continual_batch([tok_train[i] for i in cal_idx[:half]], pad_id, dev),
                collate_continual_batch([tok_train[i] for i in cal_idx[half:]], pad_id, dev),
            ]

        stage_cfg = FractalPeftConfig(
            r=rank,
            method=method,
            granularity=granularity,
            lora_rank=lora_rank,
            target_modules=target_modules,
            quantize_4bit=False,  # already quantized if quantize_4bit=True
            calib_batches=len(task_calib_batches),
            auto_prior_shield=(uses_porous and registry is None),
            seed=stage_seed,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        peft_model = get_fractal_peft_model(
            model,
            stage_cfg,
            tokenizer=tokenizer,
            task_batches=task_calib_batches,
            obstacle_registry=registry,
            loss_fn=default_causal_lm_loss,
        )
        task_tile_fisher: dict[str, np.ndarray] | None = (
            getattr(peft_model, "_last_task_tile_fisher", None) if uses_porous else None
        )

        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        stage_k = sum(int(p.numel()) for p in trainable_params)
        trainable_k_per_stage.append(stage_k)

        total_steps = max(
            1,
            math.ceil(len(tok_train) / float(batch_size * grad_accum_steps))
            * int(epochs_per_stage),
        )
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=lr * 0.1
        )

        train_gen = torch.Generator(device="cpu").manual_seed(stage_seed * 7919 + 31)
        depin_epoch = max(1, int(epochs_per_stage) // 2)
        did_depin = False
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(model, "config"):
                model.config.use_cache = False
        peft_model.train()
        final_loss = 0.0

        try:
            for ep in range(epochs_per_stage):
                order = torch.randperm(len(tok_train), generator=train_gen).tolist()
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                for start in range(0, len(order), batch_size):
                    batch = collate_continual_batch(
                        [tok_train[i] for i in order[start : start + batch_size]], pad_id, dev
                    )
                    loss = default_causal_lm_loss(peft_model, batch)
                    final_loss = float(loss.detach().item())
                    (loss / float(grad_accum_steps)).backward()
                    micro += 1
                    if micro % grad_accum_steps == 0 or (start + batch_size) >= len(order):
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                if (
                    method in ("depin_cfisher_ip", "depin_fractal_ip")
                    and not did_depin
                    and (ep + 1) == depin_epoch
                    and hasattr(peft_model, "thermal_depin_step")
                ):
                    if refresh_depin_fisher:
                        peft_model.thermal_depin_step(
                            task_tile_fisher=None,
                            task_batches=task_calib_batches,
                            loss_fn=default_causal_lm_loss,
                            optimizer=optimizer,
                        )
                    else:
                        peft_model.thermal_depin_step(
                            task_tile_fisher=task_tile_fisher,
                            optimizer=optimizer,
                        )
                    did_depin = True
        finally:
            if gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

        # Extract post-depinning active masks BEFORE merge_and_unload destroys adapters
        stage_active_masks: dict[str, np.ndarray] = (
            peft_model.extract_active_masks() if hasattr(peft_model, "extract_active_masks") else {}
        )
        tile_collision_rate: float | None
        if not stage_active_masks:
            tile_collision_rate = None
        elif stage_idx == 0:
            tile_collision_rate = 0.0
        else:
            overlap_count = 0
            active_count = 0
            for lname, cur_mask in stage_active_masks.items():
                prev_mask = seen_invaded_masks.get(lname)
                if prev_mask is not None and prev_mask.shape == cur_mask.shape:
                    overlap_count += int(np.count_nonzero(cur_mask & prev_mask))
                active_count += int(np.count_nonzero(cur_mask))
            tile_collision_rate = (
                float(overlap_count) / float(active_count) if active_count > 0 else 0.0
            )
        for lname, cur_mask in stage_active_masks.items():
            if lname in seen_invaded_masks and seen_invaded_masks[lname].shape == cur_mask.shape:
                seen_invaded_masks[lname] = seen_invaded_masks[lname] | cur_mask
            else:
                seen_invaded_masks[lname] = cur_mask.copy()

        # Merge adapter directly into base weights (keep 4-bit NF4 if quantize_4bit=True!)
        del optimizer, scheduler
        model = peft_model.merge_and_unload(dequantize_4bit=False)

        # Solidify current stage into porous-media obstacles for stages t+1..T
        rock_stats: dict[str, float] = {}
        if uses_porous and registry is not None and task_tile_fisher is not None:
            rock_stats = registry.solidify_stage(
                task_tile_fisher,
                solidification_rate=solidification_rate,
                stage_name=domain,
                seed=stage_seed,
                active_masks=(stage_active_masks if solidification_mode == "invaded" else None),
                solidification_mode=solidification_mode,
                vein_hardness=vein_hardness,
            )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Evaluate the single merged model across seen (or all) domains plus retention benchmarks
        is_last_stage = stage_idx == (len(stages) - 1)
        eval_all_domains = is_last_stage or (not eval_seen_only_intermediate)
        row_accs: list[float | None] = []
        domain_acc_map: dict[str, float] = {}
        mmlu_acc: float | None = None
        gsm8k_acc: float | None = None
        with fast_nf4_eval_cache(model):
            with temporary_gpu_lm_head(model, dev):
                for eval_idx, eval_dom in enumerate(stages):
                    if (not eval_all_domains) and eval_idx > stage_idx:
                        row_accs.append(None)
                        continue
                    max_tok = DOMAIN_MAX_NEW_TOKENS.get(eval_dom, 112)
                    acc = evaluate_continual_domain(
                        model=model,
                        tokenizer=tokenizer,
                        examples=domain_splits[eval_dom]["test"],
                        device=dev,
                        batch_size=eval_batch_size,
                        max_new_tokens=max_tok,
                    )
                    row_accs.append(acc)
                    domain_acc_map[eval_dom] = acc

            acc_matrix.append(row_accs)
            seen_vals = [float(v) for v in row_accs[: stage_idx + 1] if v is not None]
            seen_avg = float(np.mean(seen_vals)) if seen_vals else 0.0
            ret_metrics = evaluate_retention_metrics(
                model=model,
                tokenizer=tokenizer,
                wiki_paragraphs=wiki_paragraphs,
                std_math_items=std_math_items,
                batch_size=eval_batch_size,
                device=dev,
            )
            math_ret = float(ret_metrics["std_math_retention_acc"])
            wiki_ppl = float(ret_metrics["wikitext_ppl"])
            should_eval_mmlu = mmlu_items is not None and (
                is_last_stage
                or mmlu_every_n_stages <= 1
                or ((stage_idx + 1) % int(mmlu_every_n_stages) == 0)
            )
            with temporary_gpu_lm_head(model, dev):
                if should_eval_mmlu and mmlu_items is not None:
                    mmlu_acc = evaluate_mmlu_accuracy(
                        model=model,
                        tokenizer=tokenizer,
                        items=mmlu_items,
                        device=dev,
                        batch_size=(
                            min(2, max(1, eval_batch_size))
                            if (
                                getattr(model, "_cpu_embed_and_head", False)
                                or getattr(
                                    getattr(model, "base_model", None), "_cpu_embed_and_head", False
                                )
                            )
                            else min(4, max(1, eval_batch_size))
                        ),
                    )
                if gsm8k_items is not None and (not gsm8k_final_stage_only or is_last_stage):
                    gsm8k_acc = evaluate_gsm8k_accuracy(
                        model=model,
                        tokenizer=tokenizer,
                        items=gsm8k_items,
                        device=dev,
                        batch_size=(
                            min(2, max(1, eval_batch_size))
                            if (
                                getattr(model, "_cpu_embed_and_head", False)
                                or getattr(
                                    getattr(model, "base_model", None), "_cpu_embed_and_head", False
                                )
                            )
                            else eval_batch_size
                        ),
                    )

        stage_rec: dict[str, Any] = {
            "stage_index": stage_idx,
            "trained_domain": domain,
            "trainable_params": stage_k,
            "final_train_loss": final_loss,
            "domain_accuracies": domain_acc_map,
            "seen_domains_avg_acc": seen_avg,
            "math_retention_acc": math_ret,
            "wikitext_ppl": wiki_ppl,
            "tile_collision_rate": tile_collision_rate,
            "rock_stats": rock_stats,
            "elapsed_sec": time.perf_counter() - st_t0,
        }
        if mmlu_acc is not None:
            stage_rec["mmlu_retention_acc"] = mmlu_acc
        if gsm8k_acc is not None:
            stage_rec["gsm8k_retention_acc"] = gsm8k_acc
        stage_records.append(stage_rec)

    # Continual learning summary metrics after final stage T
    k_stages = len(stages)
    final_row = [float(acc_matrix[-1][s]) for s in range(k_stages) if acc_matrix[-1][s] is not None]
    diag_vals = [float(acc_matrix[s][s]) for s in range(k_stages) if acc_matrix[s][s] is not None]
    final_avg_acc = float(np.mean(final_row))
    diag_acc = float(np.mean(diag_vals))
    if k_stages > 1:
        bwt = float(np.mean([final_row[s] - diag_vals[s] for s in range(k_stages - 1)]))
        max_forgetting = float(
            np.max([max(0.0, diag_vals[s] - final_row[s]) for s in range(k_stages - 1)])
        )
    else:
        bwt = 0.0
        max_forgetting = 0.0

    if trainable_k_per_stage and len(set(trainable_k_per_stage)) != 1:
        raise AssertionError(
            f"Trainable parameter count varied across stages: {trainable_k_per_stage}"
        )

    col_vals = [
        float(sr["tile_collision_rate"])
        for sr in stage_records[1:]
        if sr.get("tile_collision_rate") is not None
    ]
    mean_tile_collision_rate: float | None = (
        float(np.mean(col_vals))
        if col_vals
        else (
            0.0
            if stage_records and stage_records[0].get("tile_collision_rate") is not None
            else None
        )
    )

    result: dict[str, Any] = {
        "method": method,
        "granularity": granularity,
        "solidification_mode": solidification_mode,
        "vein_hardness": float(vein_hardness),
        "rank": int(rank),
        "lora_rank": int(lora_rank),
        "quantize_4bit": bool(quantize_4bit),
        "lr": float(lr),
        "seed": int(seed),
        "stages": list(stages),
        "trainable_params_per_stage": trainable_k_per_stage[0] if trainable_k_per_stage else 0,
        "acc_matrix": acc_matrix,
        "final_avg_acc": final_avg_acc,
        "diagonal_plasticity_acc": diag_acc,
        "backward_transfer": bwt,
        "max_forgetting": max_forgetting,
        "mean_tile_collision_rate": mean_tile_collision_rate,
        "final_math_retention_acc": stage_records[-1]["math_retention_acc"],
        "final_wikitext_ppl": stage_records[-1]["wikitext_ppl"],
        "stage_records": stage_records,
        "total_elapsed_sec": time.perf_counter() - t_start,
    }
    if mmlu_items is not None:
        result["final_mmlu_acc"] = stage_records[-1]["mmlu_retention_acc"]
    if gsm8k_items is not None:
        result["final_gsm8k_acc"] = stage_records[-1]["gsm8k_retention_acc"]
    return result


__all__ = [
    "ContinualExample",
    "DOMAIN_MAX_NEW_TOKENS",
    "STAGE_ORDER",
    "STAGE_ORDER_8",
    "build_continual_domain_splits",
    "collate_continual_batch",
    "evaluate_continual_domain",
    "restore_linear_weights_from_cpu",
    "run_sequential_continual_trajectory",
    "snapshot_linear_weights_cpu",
    "tokenize_continual_supervised",
]
