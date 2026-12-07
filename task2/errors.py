"""Replace the latest validation-error CSV and portable HTML gallery."""

import base64
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image


def add_show_errors_argument(parser):
    parser.add_argument(
        "--show-errors", action="store_true",
        help="Replace results/misclassified.csv and results/misclassified/index.html.")


def save_errors(records, predictions, results_dir):
    """Pair views by chip_id using predictions from the same run and method.

    predictions maps method names to labels in records order. Images are embedded
    in one HTML file so reruns cannot leave stale image copies in the gallery.
    """
    records = records.reset_index(drop=True)
    columns = ["method", "image_identifier", "filename", "actual_label",
               "predicted_label", "other_side_filename", "other_side_predicted_label"]
    rows, cards = [], []
    labels = {0: "0 (authentic)", 1: "1 (counterfeit)"}
    for method, values in predictions.items():
        values = list(values)
        if len(values) != len(records):
            raise ValueError("Predictions must match the validation records in order.")
        for i, record in records.iterrows():
            if values[i] == record.true_label:
                continue
            partners = records.index[(records.chip_id == record.chip_id) & (records.index != i)]
            partner = int(partners[0]) if len(partners) == 1 else None
            other_name = Path(records.iloc[partner].image_identifier).name if partner is not None else "Unavailable"
            other_label = int(values[partner]) if partner is not None else None
            filename = Path(record.image_identifier).name
            actual, predicted = int(record.true_label), int(values[i])
            rows.append([method, record.image_identifier, filename, actual,
                         predicted, other_name, other_label])
            with Image.open(record.path) as source:
                thumbnail = source.convert("RGB")
                thumbnail.thumbnail((900, 700))
                buffer = BytesIO()
                thumbnail.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            other_text = labels[other_label] if other_label is not None else "Unavailable"
            cards.append(
                f'<article><h2>{escape(str(method))}</h2>'
                f'<img src="data:image/png;base64,{encoded}" alt="{escape(filename, quote=True)}">'
                f'<h3>{escape(filename)}</h3><p>Actual: {labels[actual]}<br>'
                f'Predicted: {labels[predicted]}</p>'
                f'<p>Other side: {escape(other_name)}<br>Other side predicted: {other_text}</p></article>')
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Validation misclassifications</title><style>'
            'body{font:16px system-ui;margin:2rem;background:#f3f4f6;color:#18202b}'
            '.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:1rem}'
            'article{background:white;padding:1rem;border:1px solid #ccd2da;border-radius:8px;overflow-wrap:anywhere}'
            'img{width:100%;height:320px;object-fit:contain}h2{font-size:1.1rem}h3{font-size:1rem}'
            '</style><body><h1>Validation misclassifications</h1>'
            f'<p>{len(rows)} error(s). Labels: 0 = authentic; 1 = counterfeit.</p>'
            + ('<div class="gallery">' + ''.join(cards) + '</div>' if cards else '<p>No misclassified images.</p>')
            + '</body></html>')
    results_dir = Path(results_dir)
    gallery = results_dir / "misclassified"
    gallery.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(results_dir / "misclassified.csv", index=False)
    (gallery / "index.html").write_text(html, encoding="utf-8")
    print(f"Saved {results_dir / 'misclassified.csv'} and {gallery / 'index.html'}")
