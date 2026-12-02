# yolov9 patches

`yolov9/` is vendored from WongKinYiu/yolov9 @ `5b1ea9a` (2024-06-10). Removed: `figure/`,
`classify/`, `segment/`, `panoptic/`, `models/segment/`, `models/panoptic/` (detection only).
`utils/` is complete.

- `0001-plots-pillow10-getbbox.patch`: `utils/plots.py` calls `FreeTypeFont.getsize`, which was
  removed in Pillow 10. Plotting labels/predictions (end-of-training val plots) then throws inside a
  worker thread. Replaced with `getbbox` (same fix as ultralytics/yolov5).

To bump upstream: copy the new tree over `yolov9/` (same exclusions), reapply with
`patch -p1 -d yolov9 < patches/<file>`, and update `YOLOV9_COMMIT` in `kd/_vendor.py`.
