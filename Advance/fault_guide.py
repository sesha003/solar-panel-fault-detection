"""Human-readable guidance for each class the model predicts."""

from __future__ import annotations

SEVERITY_ORDER = ["None", "Low", "Medium", "High"]

SEVERITY_STYLE = {
    "None": {"color": "#16a34a", "badge": "green", "label": "Healthy"},
    "Low": {"color": "#0ea5e9", "badge": "blue", "label": "Low priority"},
    "Medium": {"color": "#f59e0b", "badge": "orange", "label": "Needs attention"},
    "High": {"color": "#dc2626", "badge": "red", "label": "Urgent"},
}

FAULT_GUIDE = {
    "Clean": {
        "icon": "✨",
        "title": "Clean panel",
        "severity": "None",
        "summary": "No visible soiling or damage. The panel surface looks healthy.",
        "impact": "Operating at expected output for its conditions.",
        "action": "No action needed. Keep the routine inspection schedule.",
    },
    "Dusty": {
        "icon": "🌫️",
        "title": "Dust accumulation",
        "severity": "Medium",
        "summary": "A film of dust or dirt covers the glass and blocks part of the incoming light.",
        "impact": "Output loss that grows steadily the longer dust builds up, worst in dry, windy regions.",
        "action": "Schedule a cleaning with soft brushes and deionised water; avoid abrasive tools and cleaning at midday heat.",
    },
    "Bird-drop": {
        "icon": "🐦",
        "title": "Bird droppings",
        "severity": "Medium",
        "summary": "Concentrated droppings shade individual cells and can etch the glass coating.",
        "impact": "Local shading can create hot spots that stress cells and bypass diodes.",
        "action": "Spot-clean soon, then consider deterrents such as spikes or mesh guards around the array.",
    },
    "Snow-Covered": {
        "icon": "❄️",
        "title": "Snow cover",
        "severity": "Low",
        "summary": "Snow is covering the module, temporarily blocking light.",
        "impact": "Output drops sharply while covered but recovers once the snow slides or melts.",
        "action": "Usually let it shed naturally; if needed use a soft foam roof rake from the ground, never scrape the glass.",
    },
    "Electrical-damage": {
        "icon": "⚡",
        "title": "Electrical damage",
        "severity": "High",
        "summary": "Signs of burn marks, scorched cells, failed junction boxes or other electrical faults.",
        "impact": "Large output loss for the string and a real fire and shock risk.",
        "action": "Isolate the affected string and have a qualified technician inspect it, ideally with IR thermography.",
    },
    "Physical-Damage": {
        "icon": "💥",
        "title": "Physical damage",
        "severity": "High",
        "summary": "Cracked or shattered glass, broken frames or impact damage.",
        "impact": "Moisture can get in and corrode cells; cracks spread and the module may become unsafe.",
        "action": "Mark the module, document it with photos for warranty or insurance, and arrange replacement.",
    },
}

DEFAULT_GUIDE = {
    "icon": "🔍",
    "title": "Unrecognised class",
    "severity": "Medium",
    "summary": "The model returned a class without guidance.",
    "impact": "Unknown.",
    "action": "Review the image manually.",
}


def guide_for(label: str) -> dict:
    guide = dict(FAULT_GUIDE.get(label, DEFAULT_GUIDE))
    guide.setdefault("title", label)
    return guide


def severity_style(severity: str) -> dict:
    return SEVERITY_STYLE.get(severity, SEVERITY_STYLE["Medium"])
