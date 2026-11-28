"""Greedy rare-stratum coverage with conservative duplicate/session components."""
from collections import Counter, defaultdict
import math
import random

from .common import read_rows, read_json, write_rows, write_json, digest, sha, now, UnionFind, SPLITS


def select(ctx, count=300):
    rows = read_rows(ctx.reports / "image_inventory.jsonl")
    original = {r["id"]: r for r in read_rows(ctx.source / "manifest.jsonl")}
    pairs = read_rows(ctx.reports / "visual_similarity_pairs.jsonl")
    uf = UnionFind(len(rows))
    indexes = {r["id"]: i for i, r in enumerate(rows)}
    keys = {}
    for i, r in enumerate(rows):
        raw = original[r["id"]]
        video = (raw.get("source_video_info") or {}).get("vid_id")
        for key in (("sha", r.get("sha256")), ("group", r.get("group")),
                    ("video", r["source"], video) if video else None):
            if key and key[-1]:
                uf.union(i, keys.setdefault(key, i))
    for p in pairs:
        uf.union(indexes[p["a"]], indexes[p["b"]])
    components = defaultdict(list)
    for i in range(len(rows)):
        components[uf.find(i)].append(i)
    crossing = {g for g, ix in components.items() if len({rows[i]["split"] for i in ix})>1}
    eligible = [r for i, r in enumerate(rows) if not r["errors"] and uf.find(i) not in crossing]
    seed = ctx.cfg["seed"]
    rng = random.Random(seed)
    tie = {r["id"]: rng.random() for r in eligible}
    def strata(r):
        area = r["width"] * r["height"]
        return (["class:"+c for c in r["classes"]] + ["source:"+r["source"],
                "resolution:"+str(int(math.log2(max(area, 1)))//2),
                "objects:"+str(min(r["objects"]//3, 4)),
                "review:"+str(r.get("annotation_usage")),
                "brightness:"+str(int(r["brightness"]//50)),
                "contrast:"+str(int(r["contrast"]//20)),
                "visual:"+r["phash"][:2]] + ["flag:"+w for w in r["warnings"]])
    features = {r["id"]: strata(r) for r in eligible}
    frequencies = Counter(f for r in eligible for f in features[r["id"]])
    targets = ctx.cfg["pilot_counts"] if count == 300 else dict(zip(SPLITS, [int(count*.7), int(count*.15), count-int(count*.7)-int(count*.15)]))
    selected, used, coverage = [], set(), Counter()
    manifest_hash = sha(ctx.source/"manifest.jsonl")
    for split in SPLITS:
        candidates = [r for r in eligible if r["split"]==split]
        for _ in range(targets[split]):
            available = [r for r in candidates if uf.find(indexes[r["id"]]) not in used]
            if not available:
                break
            def score(r):
                # Diminishing returns promotes rare classes/sources and visual/quality diversity.
                value = sum((3 if f.startswith("class:") else 1) /
                            ((1+coverage[f])*math.sqrt(frequencies[f])) for f in features[r["id"]])
                return value, tie[r["id"]]
            best = max(available, key=score)
            group = uf.find(indexes[best["id"]])
            used.add(group)
            coverage.update(features[best["id"]])
            raw = original[best["id"]]
            selected.append({**best, "pilot_group": digest(sorted(rows[i]["id"] for i in components[group])),
                             "source_manifest_sha256": manifest_hash,
                             "taxonomy_sha256": ctx.taxhash, "seed": seed,
                             "source_metadata": raw, "selection_strata": features[best["id"]],
                             "semantic_state": "pending_review"})
    # Do not silently change a pilot after annotation/review starts.
    dest = ctx.dataset / "manifests/pilot_300_manifest.jsonl"
    if dest.exists():
        previous = read_rows(dest)
        if digest(previous) != digest(selected):
            raise ValueError("Pilot already exists with different selection; use a new dataset version")
    ctx.initialize()
    write_rows(dest, selected)
    write_rows(ctx.dataset / "manifests/pilot_300_manifest.csv", [{k:v for k,v in r.items() if k!="source_metadata"} for r in selected])
    report = {"created_at": now(), "seed": seed, "requested": count, "selected": len(selected),
              "targets": targets, "splits": dict(Counter(r["split"] for r in selected)),
              "sources": dict(Counter(r["source"] for r in selected)),
              "class_image_counts": {s:dict(Counter(c for r in selected if r["split"]==s for c in r["classes"])) for s in SPLITS},
              "reviewed_detection_images": sum(r["annotation_usage"]=="human_reviewed" for r in selected),
              "excluded_cross_split_components": len(crossing),
              "unknown_session_images": sum(not r["session_known"] for r in selected),
              "known_component_leakage": False, "session_independence_certified": False,
              "test_frozen": False, "taxonomy_approved": False,
              "policy": "Retain original splits, one image per duplicate/group/video component; exclude cross-split components.",
              "limitations": ["No unrecorded indoor/outdoor or scenario labels inferred.",
                              "Quality/visual strata are measured heuristics, not human scenario annotation.",
                              "No known exact/pHash<=4/group/video leakage within pilot; unknown sessions require provenance review.",
                              "Validation/test masks require real human review; test freezes on approved export."]}
    write_json(ctx.reports/"pilot_selection_report.json", report)
    (ctx.reports/"pilot_selection_report.md").write_text(
        "# Piloto semántico\n\n"+f"Seleccionadas {len(selected)} / {count}; semilla {seed}.\n\n"+
        "```json\n"+__import__("json").dumps(report, indent=2, ensure_ascii=False)+"\n```\n", encoding="utf-8")
    return report
