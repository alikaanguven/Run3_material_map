#!/usr/bin/env python3

from __future__ import annotations

from array import array
from pathlib import Path

import ROOT


ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

INPUT_ROOT = Path("/users/alikaan.gueven/opencv_matmap/muon2023_materialmap.root")
HISTOGRAM_PATH = "MiniAODPlot/h_sv_xy_all"
OUTPUT_IMAGE = Path(__file__).resolve().parent / "base images" / "muon2023_material_h_sv_xy_all_base_with_axes.png"


def configure_continuous_grayscale_palette() -> None:
    stops = array("d", [0.0, 1.0])
    red = array("d", [1.0, 0.0])
    green = array("d", [1.0, 0.0])
    blue = array("d", [1.0, 0.0])
    ROOT.TColor.CreateGradientColorTable(
        len(stops),
        stops,
        red,
        green,
        blue,
        256,
    )
    ROOT.gStyle.SetNumberContours(256)


def load_histogram(root_path: Path, histogram_path: str) -> tuple[ROOT.TFile, ROOT.TH2]:
    root_file = ROOT.TFile.Open(str(root_path))
    if not root_file or root_file.IsZombie():
        raise OSError(f"Could not open ROOT file: {root_path}")

    histogram = root_file.Get(histogram_path)
    if not histogram:
        root_file.Close()
        raise KeyError(f"Could not find histogram '{histogram_path}'")
    if not histogram.InheritsFrom("TH2"):
        root_file.Close()
        raise TypeError(f"Object '{histogram_path}' is not a TH2")

    return root_file, histogram


def main() -> None:
    configure_continuous_grayscale_palette()
    root_file, histogram = load_histogram(INPUT_ROOT, HISTOGRAM_PATH)

    try:
        canvas = ROOT.TCanvas("canvas", "material map", 1600, 1400)
        canvas.SetLeftMargin(0.12)
        canvas.SetRightMargin(0.16)
        canvas.SetBottomMargin(0.11)
        canvas.SetTopMargin(0.08)
        canvas.SetTicks(1, 1)
        canvas.SetLogz(True)

        drawn_histogram = histogram.Clone("h_sv_xy_all_plot")
        drawn_histogram.SetDirectory(0)
        x_title = drawn_histogram.GetXaxis().GetTitle() or "X"
        y_title = drawn_histogram.GetYaxis().GetTitle() or "Y"
        drawn_histogram.SetTitle(f"Muon 2023 material map;{x_title};{y_title}")
        drawn_histogram.GetXaxis().CenterTitle(True)
        drawn_histogram.GetYaxis().CenterTitle(True)
        drawn_histogram.GetXaxis().SetTitleSize(0.045)
        drawn_histogram.GetYaxis().SetTitleSize(0.045)
        drawn_histogram.GetXaxis().SetLabelSize(0.038)
        drawn_histogram.GetYaxis().SetLabelSize(0.038)

        OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)
        drawn_histogram.Draw("COLZ")
        canvas.SaveAs(str(OUTPUT_IMAGE))
    finally:
        root_file.Close()


if __name__ == "__main__":
    main()
