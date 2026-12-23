"""Solar Panel Inspector: Streamlit front end for the six-class fault classifier."""

from __future__ import annotations

import html
import io
import json
from datetime import datetime, timezone

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import UnidentifiedImageError

from fault_guide import FAULT_GUIDE, SEVERITY_ORDER, guide_for, severity_style
from inference import load_pil_image, load_predictor

st.set_page_config(
    page_title="Solar Panel Inspector",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
SEVERITY_COLORS = [severity_style(level)["color"] for level in SEVERITY_ORDER]

# Colours below are translucent tints or inherit the text colour, so every card
# reads correctly in both the light and dark themes defined in .streamlit/config.toml.
st.html(
    """
    <style>
    .block-container { padding-top: 2.2rem; max-width: 1240px; }

    .hero {
        border-radius: 20px;
        padding: 1.6rem 1.9rem;
        margin-bottom: 1.2rem;
        color: #ffffff;
        background:
            radial-gradient(circle at 88% 18%, rgba(253, 224, 71, 0.55) 0, rgba(253, 224, 71, 0) 32%),
            linear-gradient(125deg, #0f3d2e 0%, #166534 55%, #1d7a45 100%);
        box-shadow: 0 10px 30px rgba(15, 61, 46, 0.25);
    }
    .hero h1 { color: #ffffff; font-size: 2rem; margin: 0 0 0.3rem 0; padding: 0; }
    .hero p { color: rgba(255, 255, 255, 0.86); margin: 0; font-size: 1rem; }
    .hero .chips { margin-top: 0.9rem; display: flex; flex-wrap: wrap; gap: 0.45rem; }
    .hero .chip {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.8rem;
    }

    .verdict {
        display: flex; gap: 1.2rem; align-items: center;
        border-radius: 18px; padding: 1.2rem 1.3rem;
        border: 1px solid color-mix(in srgb, var(--sev) 45%, transparent);
        background: color-mix(in srgb, var(--sev) 12%, transparent);
    }
    .ring {
        --size: 112px;
        position: relative;
        flex: 0 0 var(--size); width: var(--size); height: var(--size);
        display: grid; place-items: center;
    }
    .ring::before {
        content: ""; position: absolute; inset: 0; border-radius: 50%;
        background: conic-gradient(var(--sev) calc(var(--p) * 1%), rgba(128, 128, 128, 0.2) 0);
        -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 12px), #000 calc(100% - 11px));
        mask: radial-gradient(farthest-side, transparent calc(100% - 12px), #000 calc(100% - 11px));
    }
    .ring span { position: relative; font-weight: 700; font-size: 1.35rem; line-height: 1.1; }
    .ring small { display: block; font-size: 0.7rem; opacity: 0.7; font-weight: 500; text-align: center; }
    .verdict .eyebrow {
        display: inline-block; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.06em;
        text-transform: uppercase; color: var(--sev); margin-bottom: 0.2rem;
    }
    .verdict h3 { margin: 0 0 0.3rem 0; padding: 0; font-size: 1.45rem; }
    .verdict p { margin: 0; opacity: 0.85; }

    .info-card {
        height: 100%;
        border-radius: 14px; padding: 0.95rem 1rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: rgba(128, 128, 128, 0.06);
    }
    .info-card .label {
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;
        text-transform: uppercase; opacity: 0.65; margin-bottom: 0.35rem;
    }
    .info-card .value { font-size: 0.95rem; line-height: 1.45; }

    .guide-card {
        border-radius: 16px; padding: 1.1rem 1.15rem; height: 100%;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-top: 4px solid var(--sev);
        background: rgba(128, 128, 128, 0.05);
    }
    .guide-card .head { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.5rem; }
    .guide-card .emoji { font-size: 1.6rem; }
    .guide-card h4 { margin: 0; padding: 0; font-size: 1.05rem; }
    .guide-card .sev {
        margin-left: auto; font-size: 0.72rem; font-weight: 700; border-radius: 999px;
        padding: 0.15rem 0.6rem; color: var(--sev);
        background: color-mix(in srgb, var(--sev) 15%, transparent);
    }
    .guide-card p { margin: 0.35rem 0 0 0; font-size: 0.9rem; line-height: 1.45; }
    .guide-card b { opacity: 0.75; font-weight: 600; }

    .empty-state {
        border: 1.5px dashed rgba(128, 128, 128, 0.4); border-radius: 18px;
        padding: 2.4rem 1.5rem; text-align: center; opacity: 0.85;
    }
    .empty-state .big { font-size: 2.4rem; }
    </style>
    """
)


# --------------------------------------------------------------------------- model


@st.cache_resource(show_spinner="Loading the fault detection model…")
def get_predictor():
    return load_predictor()


@st.cache_data(show_spinner=False, max_entries=512)
def classify_bytes(data: bytes) -> list[float]:
    image = load_pil_image(io.BytesIO(data))
    return get_predictor().predict_images([image])[0].tolist()


@st.cache_data(show_spinner=False, max_entries=512)
def thumbnail_bytes(data: bytes, size: int = 360) -> bytes:
    image = load_pil_image(io.BytesIO(data))
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def summarise(probabilities: list[float], class_names: list[str], threshold: float) -> dict:
    probs = np.asarray(probabilities)
    order = np.argsort(probs)[::-1]
    top, runner_up = int(order[0]), int(order[1])
    label = class_names[top]
    guide = guide_for(label)
    return {
        "label": label,
        "confidence": float(probs[top]),
        "runner_up": class_names[runner_up],
        "runner_up_confidence": float(probs[runner_up]),
        "uncertain": float(probs[top]) < threshold,
        "guide": guide,
        "severity": guide["severity"],
        "probabilities": dict(zip(class_names, map(float, probs))),
    }


# --------------------------------------------------------------------------- charts


def probability_chart(result: dict) -> alt.Chart:
    data = pd.DataFrame(
        {
            "Class": list(result["probabilities"].keys()),
            "Probability": list(result["probabilities"].values()),
        }
    )
    data["Severity"] = [guide_for(name)["severity"] for name in data["Class"]]
    data["Top"] = data["Class"] == result["label"]

    base = alt.Chart(data).encode(
        y=alt.Y("Class:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
        x=alt.X(
            "Probability:Q",
            title=None,
            scale=alt.Scale(domain=[0, 1.12]),
            axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1.0], grid=True),
        ),
    )
    bars = base.mark_bar(cornerRadiusEnd=6, height=20).encode(
        color=alt.Color(
            "Severity:N",
            scale=alt.Scale(domain=SEVERITY_ORDER, range=SEVERITY_COLORS),
            legend=None,
        ),
        opacity=alt.condition(alt.datum.Top, alt.value(1.0), alt.value(0.45)),
        tooltip=[
            alt.Tooltip("Class:N"),
            alt.Tooltip("Probability:Q", format=".2%"),
            alt.Tooltip("Severity:N"),
        ],
    )
    labels = base.mark_text(align="left", dx=6, fontWeight=600).encode(
        text=alt.Text("Probability:Q", format=".1%")
    )
    return (bars + labels).properties(height=260)


def distribution_chart(frame: pd.DataFrame) -> alt.Chart:
    counts = frame.groupby(["Prediction", "Severity"]).size().reset_index(name="Images")
    return (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=6, height=22)
        .encode(
            y=alt.Y("Prediction:N", sort="-x", title=None),
            x=alt.X("Images:Q", title="Images", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color(
                "Severity:N",
                scale=alt.Scale(domain=SEVERITY_ORDER, range=SEVERITY_COLORS),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Prediction", "Severity", "Images"],
        )
        .properties(height=max(140, 42 * len(counts)))
    )


def confusion_chart(matrix: list[list[int]], class_names: list[str]) -> alt.Chart:
    rows = []
    for i, actual in enumerate(class_names):
        total = max(sum(matrix[i]), 1)
        for j, predicted in enumerate(class_names):
            rows.append(
                {
                    "Actual": actual,
                    "Predicted": predicted,
                    "Count": int(matrix[i][j]),
                    "Share": matrix[i][j] / total,
                }
            )
    data = pd.DataFrame(rows)
    base = alt.Chart(data).encode(
        x=alt.X("Predicted:N", sort=class_names, axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("Actual:N", sort=class_names),
    )
    cells = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color(
            "Share:Q",
            scale=alt.Scale(scheme="greens", domain=[0, 1]),
            legend=alt.Legend(format="%", title="Row share"),
        ),
        tooltip=["Actual", "Predicted", "Count", alt.Tooltip("Share:Q", format=".1%")],
    )
    text = base.mark_text(fontWeight=600).encode(
        text="Count:Q",
        color=alt.condition(alt.datum.Share > 0.5, alt.value("#ffffff"), alt.value("#1f2937")),
    )
    return (cells + text).properties(height=380)


# --------------------------------------------------------------------------- UI pieces


def verdict_card(result: dict) -> None:
    guide = result["guide"]
    style = severity_style(result["severity"])
    eyebrow = "Uncertain – please review" if result["uncertain"] else style["label"]
    pct = round(result["confidence"] * 100)
    st.html(
        f"""
        <div class="verdict" style="--sev:{style['color']}">
          <div class="ring" style="--p:{pct}"><span>{pct}%<small>confidence</small></span></div>
          <div>
            <span class="eyebrow">{html.escape(eyebrow)}</span>
            <h3>{guide['icon']} {html.escape(guide['title'])}</h3>
            <p>{html.escape(guide['summary'])}</p>
          </div>
        </div>
        """
    )


def info_cards(result: dict) -> None:
    guide = result["guide"]
    cols = st.columns(3)
    items = [
        ("Severity", f"{result['severity']} · {severity_style(result['severity'])['label']}"),
        ("Likely impact", guide["impact"]),
        ("Recommended action", guide["action"]),
    ]
    for col, (label, value) in zip(cols, items):
        col.html(
            f'<div class="info-card"><div class="label">{label}</div>'
            f'<div class="value">{html.escape(value)}</div></div>'
        )


def guide_card(label: str) -> str:
    guide = guide_for(label)
    style = severity_style(guide["severity"])
    return f"""
    <div class="guide-card" style="--sev:{style['color']}">
      <div class="head">
        <span class="emoji">{guide['icon']}</span>
        <h4>{html.escape(guide['title'])}</h4>
        <span class="sev">{html.escape(guide['severity'] if guide['severity'] != 'None' else 'Healthy')}</span>
      </div>
      <p>{html.escape(guide['summary'])}</p>
      <p><b>Impact:</b> {html.escape(guide['impact'])}</p>
      <p><b>Action:</b> {html.escape(guide['action'])}</p>
    </div>
    """


def empty_state(icon: str, title: str, text: str) -> None:
    st.html(
        f'<div class="empty-state"><div class="big">{icon}</div>'
        f"<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>"
    )


def model_summary(predictor) -> dict:
    info = predictor.info or {}
    metrics = info.get("metrics", {})
    if "test_accuracy" in metrics:
        score, score_label = metrics["test_accuracy"], "Test accuracy"
    elif "val_accuracy" in metrics:
        score, score_label = metrics["val_accuracy"], "Validation accuracy"
    else:
        score, score_label = None, "Accuracy"
    return {
        "architecture": info.get("architecture", "VGG16 transfer learning"),
        "score": score,
        "score_label": score_label,
        "macro_f1": metrics.get("macro_f1"),
        "legacy": info.get("status") == "legacy",
        "trained_at": info.get("trained_at"),
    }


# --------------------------------------------------------------------------- layout

try:
    predictor = get_predictor()
except Exception as error:  # surface load problems in the UI instead of a stack trace
    st.error(f"Could not load the model: {error}")
    st.caption("Expected `models/solar_panel_vgg16.keras` and `models/class_names.json`.")
    st.stop()

class_names = predictor.class_names
summary = model_summary(predictor)

with st.sidebar:
    st.markdown("## ☀️ Solar Panel Inspector")
    st.caption("Deep-learning visual inspection for PV modules")

    st.markdown("#### Settings")
    threshold = (
        st.slider(
            "Confidence threshold",
            min_value=30,
            max_value=95,
            value=60,
            step=5,
            format="%d%%",
            help="Predictions below this confidence are flagged for manual review.",
        )
        / 100
    )

    st.markdown("#### Model")
    with st.container(border=True):
        st.markdown(f"**{summary['architecture']}**")
        if summary["score"] is not None:
            st.metric(summary["score_label"], f"{summary['score']:.1%}")
        st.caption(
            f"Input {predictor.image_size[0]}×{predictor.image_size[1]} px · {len(class_names)} classes"
        )
        if summary["legacy"]:
            st.badge("Legacy model – retrain recommended", icon=":material/history:", color="orange")
        elif summary["trained_at"]:
            st.caption(f"Trained {summary['trained_at'][:10]}")

    st.markdown("#### Classes")
    for name in class_names:
        guide = guide_for(name)
        st.markdown(f"{guide['icon']} {name}")

    st.divider()
    st.caption("Switch light / dark mode from the ⋮ menu → Settings.")

chips = "".join(f'<span class="chip">{guide_for(n)["icon"]} {html.escape(n)}</span>' for n in class_names)
score_text = f" · {summary['score_label'].lower()} {summary['score']:.0%}" if summary["score"] is not None else ""
st.html(
    f"""
    <div class="hero">
      <h1>Solar Panel Inspector</h1>
      <p>Upload a photo of a solar panel to detect soiling and damage, see how confident the model is,
      and get a recommended maintenance action.{html.escape(score_text)}</p>
      <div class="chips">{chips}</div>
    </div>
    """
)

tab_inspect, tab_batch, tab_report, tab_guide = st.tabs(
    [":material/search: Inspect", ":material/photo_library: Batch", ":material/analytics: Model report", ":material/menu_book: Fault guide"]
)

# ---- single image -----------------------------------------------------------------
with tab_inspect:
    source = st.segmented_control(
        "Image source",
        options=["Upload", "Camera"],
        format_func=lambda option: {"Upload": "📁 Upload photo", "Camera": "📷 Use camera"}[option],
        default="Upload",
        required=True,
        label_visibility="collapsed",
    )
    if source == "Camera":
        picture = st.camera_input("Take a photo of the panel")
    else:
        picture = st.file_uploader("Upload a solar panel image", type=UPLOAD_TYPES, key="single")

    if picture is None:
        empty_state("🔆", "No image yet", "Upload or capture a photo of a solar panel to start the inspection.")
    else:
        data = picture.getvalue()
        try:
            image = load_pil_image(io.BytesIO(data))
            with st.spinner("Inspecting panel…"):
                result = summarise(classify_bytes(data), class_names, threshold)
        except (UnidentifiedImageError, OSError):
            result = None
            st.error("That file could not be read as an image. Please try a JPG or PNG.")

    if picture is not None and result is not None:
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            st.image(image, caption=getattr(picture, "name", "Camera capture"), width="stretch")
        with right:
            verdict_card(result)
            if result["uncertain"]:
                st.warning(
                    f"Confidence is below {threshold:.0%}. Second guess: **{result['runner_up']}** "
                    f"({result['runner_up_confidence']:.1%}). Retake the photo closer and in good light, "
                    "or review it manually.",
                    icon=":material/help:",
                )
            st.markdown("##### Class probabilities")
            st.altair_chart(probability_chart(result), width="stretch")

        info_cards(result)

        report = {
            "file": getattr(picture, "name", "camera_capture"),
            "inspected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prediction": result["label"],
            "confidence": round(result["confidence"], 4),
            "severity": result["severity"],
            "needs_review": result["uncertain"],
            "recommended_action": result["guide"]["action"],
            "probabilities": {k: round(v, 4) for k, v in result["probabilities"].items()},
            "model": {"architecture": summary["architecture"], "input_size": list(predictor.image_size)},
        }
        st.download_button(
            "Download inspection report (JSON)",
            data=json.dumps(report, indent=2),
            file_name="solar_panel_inspection.json",
            mime="application/json",
            icon=":material/download:",
        )

# ---- batch ------------------------------------------------------------------------
with tab_batch:
    files = st.file_uploader(
        "Upload several panel images",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key="batch",
        help="Inspect a whole array or drone survey at once.",
    )

    if not files:
        empty_state("🗂️", "Inspect many panels at once", "Drop a set of images to get a fleet summary, a gallery and a CSV report.")
    else:
        rows, thumbs = [], {}
        progress = st.progress(0.0, text="Inspecting images…")
        for index, file in enumerate(files, start=1):
            data = file.getvalue()
            try:
                result = summarise(classify_bytes(data), class_names, threshold)
                thumbs[file.name] = thumbnail_bytes(data)
                rows.append(
                    {
                        "File": file.name,
                        "Prediction": result["label"],
                        "Confidence": result["confidence"],
                        "Severity": result["severity"],
                        "Needs review": result["uncertain"],
                        "Second guess": result["runner_up"],
                        "Recommended action": result["guide"]["action"],
                    }
                )
            except (UnidentifiedImageError, OSError):
                rows.append({"File": file.name, "Prediction": "Unreadable", "Confidence": 0.0,
                             "Severity": "Medium", "Needs review": True, "Second guess": "",
                             "Recommended action": "File could not be opened as an image."})
            progress.progress(index / len(files), text=f"Inspected {index} of {len(files)}")
        progress.empty()

        frame = pd.DataFrame(rows)
        frame["Severity"] = pd.Categorical(frame["Severity"], categories=SEVERITY_ORDER, ordered=True)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Images", len(frame), border=True)
        k2.metric("Healthy", int((frame["Severity"] == "None").sum()), border=True)
        k3.metric("Needs attention", int(frame["Severity"].isin(["Low", "Medium"]).sum()), border=True)
        k4.metric("Urgent", int((frame["Severity"] == "High").sum()), border=True)
        k5.metric("Low confidence", int(frame["Needs review"].sum()), border=True)

        chart_col, filter_col = st.columns([1.4, 1], gap="large")
        with chart_col:
            st.markdown("##### Condition breakdown")
            st.altair_chart(distribution_chart(frame), width="stretch")
        with filter_col:
            st.markdown("##### Filter")
            shown = st.pills(
                "Severity",
                options=SEVERITY_ORDER,
                default=SEVERITY_ORDER,
                selection_mode="multi",
                format_func=lambda s: severity_style(s)["label"],
            )
            only_review = st.toggle("Only low-confidence images")
            sort_by = st.radio("Sort by", ["Severity", "Confidence"], horizontal=True)

        view = frame[frame["Severity"].isin(shown or [])]
        if only_review:
            view = view[view["Needs review"]]
        view = (
            view.sort_values(["Severity", "Confidence"], ascending=[False, True])
            if sort_by == "Severity"
            else view.sort_values("Confidence")
        )

        st.markdown(f"##### Gallery · {len(view)} image(s)")
        if view.empty:
            st.caption("No images match the current filter.")
        grid = st.columns(4)
        for position, (_, row) in enumerate(view.iterrows()):
            with grid[position % 4].container(border=True):
                if row["File"] in thumbs:
                    st.image(thumbs[row["File"]], width="stretch")
                style = severity_style(str(row["Severity"]))
                icon = guide_for(row["Prediction"])["icon"] if row["Prediction"] in FAULT_GUIDE else "⚠️"
                st.badge(f"{icon} {row['Prediction']}", color=style["badge"])
                review = " · review" if row["Needs review"] else ""
                st.caption(f"{row['File']} — {row['Confidence']:.0%}{review}")

        st.markdown("##### Results table")
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            column_config={
                "Confidence": st.column_config.ProgressColumn("Confidence", format="percent", min_value=0, max_value=1),
                "Needs review": st.column_config.CheckboxColumn("Needs review"),
            },
        )
        st.download_button(
            "Download results (CSV)",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="solar_panel_batch_report.csv",
            mime="text/csv",
            icon=":material/download:",
        )

# ---- model report -----------------------------------------------------------------
with tab_report:
    info = predictor.info or {}
    metrics = info.get("metrics", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Architecture", summary["architecture"].split(" ")[0], border=True)
    m2.metric(summary["score_label"], f"{summary['score']:.1%}" if summary["score"] is not None else "—", border=True)
    m3.metric("Macro F1", f"{summary['macro_f1']:.2f}" if summary["macro_f1"] is not None else "—", border=True)
    m4.metric("Input size", f"{predictor.image_size[0]}×{predictor.image_size[1]}", border=True)

    if summary["legacy"]:
        st.info(
            "This is the original model exported from the basic project. It was scored on the "
            "validation split only, so there is no per-class breakdown yet. Run "
            "`notebooks/solar_panel_training.ipynb` to train the improved model; it writes a held-out "
            "test report that appears here automatically.",
            icon=":material/info:",
        )

    per_class = metrics.get("per_class")
    matrix = metrics.get("confusion_matrix")
    if per_class:
        left, right = st.columns([1, 1.1], gap="large")
        with left:
            st.markdown("##### Per-class performance (test set)")
            table = pd.DataFrame(
                [{"Class": name, **values} for name, values in per_class.items()]
            )
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    "precision": st.column_config.ProgressColumn("Precision", format="percent", min_value=0, max_value=1),
                    "recall": st.column_config.ProgressColumn("Recall", format="percent", min_value=0, max_value=1),
                    "f1": st.column_config.ProgressColumn("F1", format="percent", min_value=0, max_value=1),
                    "support": st.column_config.NumberColumn("Images"),
                },
            )
        with right:
            if matrix:
                st.markdown("##### Confusion matrix")
                st.altair_chart(confusion_chart(matrix, class_names), width="stretch")

    dataset = info.get("dataset", {})
    if dataset.get("class_counts"):
        st.markdown("##### Training data")
        counts = pd.DataFrame(
            {"Class": list(dataset["class_counts"].keys()), "Images": list(dataset["class_counts"].values())}
        )
        st.altair_chart(
            alt.Chart(counts)
            .mark_bar(cornerRadiusEnd=6, height=20, color="#16a34a")
            .encode(y=alt.Y("Class:N", sort="-x", title=None), x=alt.X("Images:Q"), tooltip=["Class", "Images"])
            .properties(height=230),
            width="stretch",
        )
        if dataset.get("splits"):
            st.caption(" · ".join(f"{k}: {v} images" for k, v in dataset["splits"].items()))

    with st.expander("Raw model metadata"):
        st.json(info or {"note": "models/model_info.json not found"})

# ---- fault guide ------------------------------------------------------------------
with tab_guide:
    st.markdown("What each condition means and what to do about it.")
    ordered = sorted(class_names, key=lambda n: SEVERITY_ORDER.index(guide_for(n)["severity"]), reverse=True)
    for start in range(0, len(ordered), 3):
        cols = st.columns(3)
        for col, name in zip(cols, ordered[start : start + 3]):
            col.html(guide_card(name))
    st.caption(
        "Guidance is general maintenance advice. Electrical and physical damage should always be "
        "checked by a qualified technician."
    )
