"""Synthetic-but-realistic construction site report generator.

Real defect/safety logs are confidential, so we simulate them with the properties
that make the real problem hard:
  * free text written in a hurry (abbreviations, typos, lowercase, missing words)
  * overlapping vocabulary between categories ("water" -> waterproofing, plumbing, electrical)
  * severity that depends on *context*, not just the defect (workers present, injury, cordoned off)
  * class imbalance (few Critical reports) and ~4% label noise from human reporters
  * a separate "drift" batch from a new type of project (solar / EV / battery installs)

Run:  python data/generate_data.py
"""
from __future__ import annotations

import csv
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
N_REPORTS = 4000
N_DRIFT = 400
OUT_DIR = Path(__file__).resolve().parent

SEVERITIES = ["Low", "Medium", "High", "Critical"]

ELEMENTS = ["beam", "column", "slab edge", "retaining wall", "transfer beam", "precast panel", "footing", "shear wall"]
ROOMS = ["bathroom", "kitchen", "laundry", "ensuite", "lobby", "corridor", "bedroom", "plant room"]
PLANT = ["excavator", "telehandler", "mobile crane", "scissor lift", "forklift", "concrete pump", "bobcat"]

# (template, base severity index 0..3)
TEMPLATES: dict[str, list[tuple[str, int]]] = {
    "Structural": [
        ("hairline crack observed in {element} at {loc}", 0),
        ("crack in {element} at {loc} approx {n}mm wide and appears to be widening", 3),
        ("rebar exposed on {element} at {loc}, cover concrete spalled", 2),
        ("honeycombing visible on {element} after formwork stripped at {loc}", 1),
        ("{element} deflecting visibly at {loc}, props removed early", 3),
        ("missing bolts on steel connection at {loc}", 2),
        ("bracket fixing to {element} loose at {loc}", 1),
        ("core hole drilled through {element} at {loc} without engineer approval", 2),
    ],
    "Waterproofing": [
        ("water ponding on roof membrane at {loc} after rain", 1),
        ("membrane lap not sealed at {loc}", 1),
        ("active leak through ceiling at {loc}, water dripping onto floor", 2),
        ("damp patch on plasterboard at {loc}, moisture reading {n}%", 1),
        ("water tracking down wall into electrical riser at {loc}", 3),
        ("missing head flashing above window at {loc}", 1),
        ("shower waterproofing failed flood test in {room} at {loc}", 2),
        ("cladding cavity has no drainage gap at {loc}", 1),
    ],
    "Electrical": [
        ("exposed live conductors in switchboard at {loc}", 3),
        ("cover plate missing from power outlet at {loc}", 1),
        ("temporary power lead lying in water at {loc}", 3),
        ("RCD not tripping on test at {loc}", 2),
        ("cable tray overloaded and sagging at {loc}", 1),
        ("light fitting not working in {room} at {loc}", 0),
        ("extension lead with damaged insulation at {loc}", 2),
        ("distribution board left unlocked at {loc}", 1),
    ],
    "Plumbing": [
        ("dripping tap in {room} at {loc}", 0),
        ("pipe joint weeping under sink in {room} at {loc}", 1),
        ("no hot water to {room} at {loc}", 1),
        ("burst pipe flooding {room} at {loc}", 3),
        ("floor waste blocked and backing up at {loc}", 2),
        ("pipe lagging missing in ceiling space at {loc}", 0),
        ("gas smell near meter at {loc}", 3),
        ("toilet cistern running continuously in {room} at {loc}", 0),
    ],
    "Fire Safety": [
        ("fire door propped open with a wedge at {loc}", 2),
        ("penetration through fire rated wall not fire stopped at {loc}", 2),
        ("fire extinguisher missing from bracket at {loc}", 1),
        ("exit sign not illuminated at {loc}", 1),
        ("fire alarm zone isolated while hot works underway at {loc}", 3),
        ("intumescent sealant cracked around service penetration at {loc}", 1),
        ("egress route blocked by stacked materials at {loc}", 2),
        ("sprinkler head painted over at {loc}", 1),
    ],
    "Working at Height": [
        ("edge protection missing on slab edge at {loc}", 3),
        ("scaffold tag out of date at {loc}", 1),
        ("worker observed not clipped on in EWP basket at {loc}", 2),
        ("ladder not secured or tied off at {loc}", 1),
        ("toe board missing on scaffold platform at {loc}", 1),
        ("worker fell from step ladder at {loc}", 3),
        ("penetration void cover not marked or fixed at {loc}", 2),
        ("harness anchor point not certified at {loc}", 2),
    ],
    "Plant & Equipment": [
        ("{plant} operating without spotter near pedestrians at {loc}", 2),
        ("crane lift carried out in high winds at {loc}", 3),
        ("{plant} reversing alarm not working at {loc}", 1),
        ("hydraulic oil leak from {plant} at {loc}", 1),
        ("{plant} pre-start checklist not completed at {loc}", 0),
        ("near miss: {plant} swung load over workers at {loc}", 3),
        ("guard removed from drop saw at {loc}", 2),
        ("{plant} parked on unstable ground at {loc}", 2),
    ],
    "Finishes": [
        ("paint scuffed on wall in {room} at {loc}", 0),
        ("floor tile cracked in {room} at {loc}", 0),
        ("door not closing properly in {room} at {loc}", 0),
        ("gap between skirting and floor in {room} at {loc}", 0),
        ("carpet lifting at seam in {room} at {loc}", 1),
        ("plasterboard joint visible under lighting at {loc}", 0),
        ("benchtop chipped in {room} at {loc}", 0),
        ("silicone bead uneven around bath in {room} at {loc}", 0),
    ],
}

# Context modifiers -> shift in severity. This is what makes severity *contextual*.
MODIFIERS = [
    ("workers present in the area", 1),
    ("injury reported, first aid given", 2),
    ("public footpath directly below", 1),
    ("repeat issue, reported last week as well", 1),
    ("area already cordoned off", -1),
    ("contractor rectifying today", -1),
    ("no immediate risk", -1),
    ("photo attached", 0),
    ("reported by site manager", 0),
    ("please advise", 0),
    ("subbie notified", 0),
    ("found during walkthrough", 0),
    ("client noticed during inspection", 0),
]

# Light phrases from *other* categories (cross-talk that confuses naive keyword rules)
CROSS_TALK = [
    "also some water on the floor nearby",
    "electrician on site this afternoon",
    "plumber to check",
    "painter waiting to finish area",
    "scaffold being dismantled next door",
    "fire engineer visiting tomorrow",
    "crane booked for thursday",
    "engineer to review",
]

ABBREV = {
    "approximately": "approx", "level": "lvl", "between": "b/w", "with": "w/", "without": "w/o",
    "and": "&", "contractor": "contr", "please": "pls", "reported": "rptd", "already": "alrdy",
}

DRIFT_TEMPLATES = [
    ("solar inverter fault light on at {loc}", 1, "Electrical"),
    ("EV charger isolator not labelled at {loc}", 1, "Electrical"),
    ("battery storage unit overheating at {loc}", 3, "Electrical"),
    ("PV array string cable unsupported on roof at {loc}", 2, "Electrical"),
    ("heat pump condensate draining onto deck at {loc}", 1, "Plumbing"),
    ("rooftop solar rail fixings penetrate membrane at {loc}", 2, "Waterproofing"),
    ("installer on roof without harness fitting PV panels at {loc}", 3, "Working at Height"),
    ("charger bollard damaged by vehicle at {loc}", 1, "Electrical"),
]


def random_location(rng: random.Random) -> str:
    choice = rng.randint(0, 6)
    if choice == 0:
        return f"level {rng.randint(1, 12)} {rng.choice(['north', 'south', 'east', 'west'])} wing"
    if choice == 1:
        return f"basement carpark B{rng.randint(1, 3)}"
    if choice == 2:
        return f"unit {rng.randint(1, 12)}{rng.randint(0, 2)}{rng.randint(1, 9)}"
    if choice == 3:
        return f"stairwell {rng.choice('ABCD')}"
    if choice == 4:
        return "roof plant room"
    if choice == 5:
        return f"grid line {rng.choice('ABCDEFGH')}/{rng.randint(1, 9)}"
    return "lift core"


def messy(text: str, rng: random.Random) -> str:
    """Make text look like it was typed on a phone on site."""
    words = text.split()
    out = []
    for w in words:
        lw = w.lower()
        if lw in ABBREV and rng.random() < 0.35:
            w = ABBREV[lw]
        elif len(w) > 4 and rng.random() < 0.03:  # transposition typo
            i = rng.randint(1, len(w) - 3)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    text = " ".join(out)
    r = rng.random()
    if r < 0.45:
        text = text.lower()
    elif r < 0.55:
        text = text.upper()
    else:
        text = text[0].upper() + text[1:]
    if rng.random() < 0.5:
        text += rng.choice([".", "", "!!", " - urgent?", "..."])
    return text


def fill(template: str, rng: random.Random) -> str:
    return template.format(
        loc=random_location(rng),
        element=rng.choice(ELEMENTS),
        room=rng.choice(ROOMS),
        plant=rng.choice(PLANT),
        n=rng.randint(2, 30),
    )


def make_report(rng: random.Random, category: str) -> tuple[str, str]:
    template, base = rng.choice(TEMPLATES[category])
    parts = [fill(template, rng)]
    shift = 0
    for _ in range(rng.choice([0, 1, 1, 2])):  # 0-2 context phrases
        mod, s = rng.choices(MODIFIERS, [1.0 if m[1] > 0 else 1.5 if m[1] < 0 else 3.0 for m in MODIFIERS])[0]
        if mod not in parts:
            parts.append(mod)
            shift += s
    if rng.random() < 0.2:
        parts.append(rng.choice(CROSS_TALK))
    sev = max(0, min(3, base + shift))
    if rng.random() < 0.04:  # human disagreement on severity
        sev = max(0, min(3, sev + rng.choice([-1, 1])))
    text = messy(", ".join(parts), rng)
    return text, SEVERITIES[sev]


def main() -> None:
    rng = random.Random(SEED)
    cats = list(TEMPLATES)
    # Imbalanced category mix, roughly what a mid-rise residential project log looks like
    weights = [0.09, 0.14, 0.13, 0.12, 0.10, 0.12, 0.08, 0.22]
    start = datetime(2026, 1, 5, 7, 0)
    rows = []
    for i in range(N_REPORTS):
        cat = rng.choices(cats, weights)[0]
        text, sev = make_report(rng, cat)
        label = cat
        if rng.random() < 0.04:  # mislabelled by reporter
            label = rng.choice(cats)
        ts = start + timedelta(minutes=rng.randint(0, 60 * 24 * 300))
        rows.append({"report_id": f"R{i:05d}", "created_at": ts.isoformat(), "text": text,
                     "category": label, "severity": sev})
    rows.sort(key=lambda r: r["created_at"])

    with open(OUT_DIR / "reports.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    drift = []
    for i in range(N_DRIFT):
        if rng.random() < 0.6:
            t, base, cat = rng.choice(DRIFT_TEMPLATES)
            text = messy(fill(t, rng), rng)
            sev = SEVERITIES[base]
        else:
            cat = rng.choices(cats, weights)[0]
            text, sev = make_report(rng, cat)
        drift.append({"report_id": f"D{i:05d}", "created_at": "2026-11-20T08:00:00", "text": text,
                      "category": cat, "severity": sev})
    with open(OUT_DIR / "drift_batch.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(drift[0]))
        w.writeheader()
        w.writerows(drift)

    summary = {
        "n_reports": len(rows),
        "category_counts": {c: sum(r["category"] == c for r in rows) for c in cats},
        "severity_counts": {s: sum(r["severity"] == s for r in rows) for s in SEVERITIES},
        "n_drift": len(drift),
    }
    (OUT_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
