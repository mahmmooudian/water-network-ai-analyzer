# Night-mode engineering workbench (2.0.0a9)

The display layer uses semantic design tokens for surfaces, typography,
controls, status messages, focus, chart grid/labels/traces, and schematic
equipment colors. Dark appearance is an explicit option, not an inversion
filter: reservoir/tank shapes and outline colors, signed flow annotations,
pressure ramp and selection rings remain visually distinct. Both themes share
unchanged simulation readings and recorded model/verification results.

The top-bar Appearance select supports System (OS preference, including live
preference changes), Light, and Night. Browser local storage preserves a
manual preference when permitted; storage exceptions fall back gracefully.
Theme changes preserve the current scenario, replay hour, asset, and layer.
Comparison series A/B use distinct colors and solid/dashed strokes. Chart ticks
choose precision according to the displayed interval rather than hardcoding a
single decimal. All controls remain usable in the self-contained preview.

Validation in the Linux CPU workspace:
- 115/115 existing Python tests passed.
- 19 existing Chromium interaction groups passed at 1440×1000 and 390×844.
- Nine additional appearance test groups passed: automatic system theme and
  changes, manual override, reload persistence, selected asset/hour preserved,
  computed color contrast, map/table, comparison/model/evidence views, mobile
  layout and offline CSV. The 20 sampled contrast ratios were at least 4.74:1
  (text criteria >=4.5:1; chart traces >=3:1). This is a scoped check, not WCAG
  certification.
- Standalone local HTML made zero HTTP(S) requests; no browser page errors.
- Screenshots are actual captures of the application, not design mockups.
- No new field validation, operational control, or model-performance claims.

Run the browser regression with `scripts/monitor_browser_test.py`. Run the
appearance checks with `scripts/monitor_theme_test.py --url http://127.0.0.1:8767
--preview preview/Water_Network_AI_Monitoring_Preview.html --out /tmp/night-check`,
while the local dashboard is running. Chromium/Playwright is required.
See the JSON and unittest logs in this directory.
