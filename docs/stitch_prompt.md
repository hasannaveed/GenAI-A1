# Google Stitch prompt (paste at https://stitch.withgoogle.com, choose "Web" / desktop)

Design a clean, modern, dark-themed web application called **"GenAI Studio"** for AI image restoration and face-to-sketch generation.

**Global layout**
- Top header: app name "GenAI Studio", small subtitle "Image restoration & face-to-sketch generation", and a green status pill "API: ok" on the right.
- Below the header a horizontal tab bar with exactly four workspaces: **Universal Restoration**, **Hard-Routed Restoration**, **Soft Mixture-of-Experts Restoration**, **Face-to-Sketch Generator**. The active tab is highlighted with a periwinkle-blue pill (#6c8cff).
- Colours: page background #0b1020, cards #121a2f with 1px borders #223055 and rounded-2xl corners, accent periwinkle #6c8cff, secondary teal #38e1c0, text slate. Font: Inter.
- Responsive: two columns on desktop (left controls 360px, right results), stacked on mobile.

**Workspaces 1-3 (restoration)**
- Left column, card "1 · Input image": "Upload image" button, a row of six small sample thumbnails (cats and dogs), and a preview of the selected image.
- Left column, card "2 · Corruption": checkbox "My image is already corrupted", segmented buttons for Type (None, Salt & pepper, Gaussian blur, Occlusion), segmented buttons for Severity (Low, Medium, High), and a full-width primary button "Corrupt & restore".
- Right column, card "Result": four square image panels in a row — "Clean", "Model input", "Restored" (with a Download link), "Absolute error" (heat-map) — then stat tiles for "Inference time" (ms) and "Corruption settings".
- Workspace 2 adds a card "Classifier probabilities & routing" with tiles "Predicted corruption" and "Selected expert" and four horizontal probability bars (clean, salt pepper, blur, occlusion).
- Workspace 3 adds a card "Soft routing weights" with tiles "Dominant branch" and "Strong contributors" and four horizontal weight bars (identity, salt pepper, blur, occlusion), the dominant bar in teal.

**Workspace 4 (Face-to-Sketch Generator)**
- Left: card "1 · Photograph" with "Upload image", "Use webcam" (shows a live video preview with a "Capture photo" button), sample face thumbnails; card "2 · Sketch style" with three segmented buttons Style 1 / Style 2 / Style 3 and a primary button "Generate sketch".
- Right: card "Result" showing the original photograph and the generated sketch side by side, a "Download" link under the sketch, and a tile with the inference time.

After Stitch generates the screens: take screenshots of every generated screen (and the Stitch project page showing the prompt/history) and save them to `report/figs/stitch_*.png` as evidence for the report.
