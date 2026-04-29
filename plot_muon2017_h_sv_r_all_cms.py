#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import ROOT


DEFAULT_INPUT = Path("/users/alikaan.gueven/opencv_matmap/muon2017_materialmap.root")
DEFAULT_HISTOGRAM = "MiniAODPlot/h_sv_r_all"
DEFAULT_OUTPUT = Path("/users/alikaan.gueven/opencv_matmap/plots/muon2017_h_sv_r_all_cms.pdf")

AXIS_TITLE_SIZE = 0.046
AXIS_LABEL_SIZE = 0.040
CMS_TEXT_SIZE = 0.050
PRELIMINARY_TEXT_SIZE = 0.036
LUMINOSITY_TEXT_SIZE = 0.034


def configure_style() -> None:
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)

    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetOptTitle(0)
    ROOT.gStyle.SetCanvasColor(ROOT.kWhite)
    ROOT.gStyle.SetPadColor(ROOT.kWhite)
    ROOT.gStyle.SetFrameFillColor(ROOT.kWhite)
    ROOT.gStyle.SetFrameLineColor(ROOT.kBlack)
    ROOT.gStyle.SetEndErrorSize(0)
    ROOT.gStyle.SetErrorX(0)
    ROOT.gStyle.SetTitleFont(42, "XYZ")
    ROOT.gStyle.SetLabelFont(42, "XYZ")
    ROOT.gStyle.SetTitleSize(AXIS_TITLE_SIZE, "XYZ")
    ROOT.gStyle.SetLabelSize(AXIS_LABEL_SIZE, "XYZ")
    ROOT.gStyle.SetPadTickX(1)
    ROOT.gStyle.SetPadTickY(1)


def load_histogram(root_path: Path, histogram_path: str) -> ROOT.TH1:
    root_file = ROOT.TFile.Open(str(root_path))
    if not root_file or root_file.IsZombie():
        raise RuntimeError(f"Could not open ROOT file: {root_path}")

    histogram = root_file.Get(histogram_path)
    if not histogram:
        root_file.Close()
        raise RuntimeError(f"Could not find histogram '{histogram_path}' in {root_path}")
    if not histogram.InheritsFrom("TH1") or histogram.InheritsFrom("TH2"):
        root_file.Close()
        raise RuntimeError(f"Object '{histogram_path}' in {root_path} is not a one-dimensional TH1")

    plot_histogram = histogram.Clone(f"{histogram.GetName()}_cms_plot")
    plot_histogram.SetDirectory(0)
    root_file.Close()
    return plot_histogram


def style_histogram(histogram: ROOT.TH1) -> None:
    x_axis = histogram.GetXaxis()
    y_axis = histogram.GetYaxis()

    x_axis.SetTitle("Vertex r (cm)")
    y_axis.SetTitle("Vertex counts")
    x_axis.CenterTitle(False)
    y_axis.CenterTitle(False)
    x_axis.SetTitleSize(AXIS_TITLE_SIZE)
    y_axis.SetTitleSize(AXIS_TITLE_SIZE)
    x_axis.SetLabelSize(AXIS_LABEL_SIZE)
    y_axis.SetLabelSize(AXIS_LABEL_SIZE)
    x_axis.SetTitleOffset(1.05)
    y_axis.SetTitleOffset(1.22)
    x_axis.SetNdivisions(510)
    y_axis.SetNdivisions(510)

    indigo = ROOT.TColor.GetColor("#4B0082")
    histogram.SetLineColor(indigo)
    histogram.SetMarkerColor(indigo)
    histogram.SetLineWidth(2)
    histogram.SetMarkerStyle(20)
    histogram.SetMarkerSize(0)
    histogram.SetFillStyle(0)
    # histogram.SetMinimum(0.5)
    histogram.SetMaximum(histogram.GetMaximum() * 8.0)


def draw_cms_labels(luminosity: str, extra_label: str) -> None:
    latex = ROOT.TLatex()
    latex.SetNDC(True)
    latex.SetTextColor(ROOT.kBlack)

    latex.SetTextFont(61)
    latex.SetTextSize(CMS_TEXT_SIZE)
    latex.SetTextAlign(11)
    latex.DrawLatex(0.138, 0.894, "CMS")

    latex.SetTextFont(52)
    latex.SetTextSize(PRELIMINARY_TEXT_SIZE)
    latex.DrawLatex(0.234, 0.894, extra_label)

    latex.SetTextFont(42)
    latex.SetTextSize(LUMINOSITY_TEXT_SIZE)
    latex.SetTextAlign(31)
    latex.DrawLatex(0.955, 0.894, luminosity)


def make_plot(input_path: Path, histogram_path: str, output_path: Path, luminosity: str, extra_label: str) -> None:
    configure_style()
    histogram = load_histogram(input_path, histogram_path)
    style_histogram(histogram)

    canvas = ROOT.TCanvas("canvas", "canvas", 800, 700)
    canvas.SetLeftMargin(0.14)
    canvas.SetRightMargin(0.045)
    canvas.SetBottomMargin(0.13)
    canvas.SetTopMargin(0.12)
    canvas.SetTicks(1, 1)
    canvas.SetLogy(True)

    histogram.Draw("HIST")
    draw_cms_labels(luminosity, extra_label)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.SaveAs(str(output_path))
    canvas.Close()

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"ROOT did not write output file: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MiniAODPlot/h_sv_r_all with CMS-style labels.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input ROOT file.")
    parser.add_argument("--histogram", default=DEFAULT_HISTOGRAM, help="Histogram path inside the ROOT file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output PDF path.")
    parser.add_argument("--luminosity", default="41.5 fb^{-1} (13 TeV)", help="Luminosity label for the top right.")
    parser.add_argument("--extra-label", default="Preliminary", help="Italic label next to CMS.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    make_plot(args.input, args.histogram, args.output, args.luminosity, args.extra_label)
    print(args.output)


if __name__ == "__main__":
    main()
