# SCALE: Interactive Results Viewer

## Run
- Open `SCALE_demo.html` in a modern browser (Chrome / Firefox / Edge).
- Fully offline. No server, no network, no install.

## Scenes
| Scene | Dataset |
|---|---|
| cafe1-1 | OpenLORIS |
| fr3_long_office | TUM RGB-D |
| hall_01 | M2DGR |
| KITTI-05 | KITTI |
| ori_r05 | ScaRF-ORI |
| observatory_02 | Oxford Spires |

## Controls
- Drag: orbit. Wheel: zoom. Shift / middle-drag: pan.
- View presets: Reset / Top / Front / Iso.
- Right panel: per-system trajectory toggles (ATE RMSE shown), loop-candidate and chunk-node toggles, point size.
- Click a loop-candidate edge: side-by-side inspector of the two linked chunks.

## Notes
- Point clouds are SCALE's own reconstruction from RGB frames only.
- Trajectories are aligned to ground truth (Umeyama, translation). Units: meters.
