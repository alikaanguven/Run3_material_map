#!/usr/bin/env python3

from pathlib import Path

import cv2
import numpy as np
import ROOT


ROOT.gROOT.SetBatch(True)

INPUT_ROOT = Path("/users/alikaan.gueven/opencv_matmap/muon2018_materialmap.root")
HISTOGRAM_PATH = "MiniAODPlot/h_sv_xy_all"
OUTPUT_IMAGE = Path(__file__).resolve().parent / "base images" / "muon2018_material_h_sv_xy_all_base.png"


root_file = ROOT.TFile.Open(str(INPUT_ROOT))
histogram = root_file.Get(HISTOGRAM_PATH)

nx = histogram.GetXaxis().GetNbins()
ny = histogram.GetYaxis().GetNbins()
flat = np.frombuffer(histogram.GetArray(), dtype=np.float64, count=(nx + 2) * (ny + 2))
values = flat.reshape((ny + 2, nx + 2))[1:-1, 1:-1]
values = np.flipud(values).astype(np.float32)

base_image = cv2.normalize(np.log1p(values), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUTPUT_IMAGE), base_image)

root_file.Close()
