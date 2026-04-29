#!/usr/bin/env python

from __future__ import print_function

import argparse
import os
import subprocess
import sys
from array import array


REPO_ROOT = "/users/alikaan.gueven/opencv_matmap"
OUTPUT_DIR = os.path.join(REPO_ROOT, "clean_image_workflow", "plots")

YEARS = ("2017", "2018", "2022", "2023")

SOURCE_JOBS = [
    (
        os.path.join(REPO_ROOT, "muon{year}_materialmap.root"),
        "MiniAODPlot/h_sv_xy_all",
        "muon{year}_material_h_sv_xy_all_filled_bins",
        "log",
    ),
    (
        os.path.join(REPO_ROOT, "mapveto", "root", "matmap{year}.root"),
        "material_map",
        "matmap{year}_filled_bins",
        "linear",
    ),
]

OUTPUT_FORMATS = ("png",)

HISTOGRAM_PIXELS = 2400
LEFT_MARGIN_PIXELS = 520
RIGHT_MARGIN_PIXELS = 384
BOTTOM_MARGIN_PIXELS = 264
TOP_MARGIN_PIXELS = 96
CANVAS_WIDTH_PIXELS = LEFT_MARGIN_PIXELS + HISTOGRAM_PIXELS + RIGHT_MARGIN_PIXELS
CANVAS_HEIGHT_PIXELS = TOP_MARGIN_PIXELS + HISTOGRAM_PIXELS + BOTTOM_MARGIN_PIXELS


ROOT = None


def load_root():
    global ROOT
    if ROOT is None:
        import ROOT as loaded_root

        ROOT = loaded_root
    return ROOT


def configure_root():
    ROOT = load_root()
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetOptTitle(0)
    ROOT.gStyle.SetCanvasColor(ROOT.kWhite)
    ROOT.gStyle.SetPadColor(ROOT.kWhite)
    ROOT.gStyle.SetFrameFillColor(ROOT.kWhite)
    ROOT.gStyle.SetFrameLineColor(ROOT.kBlack)
    ROOT.gStyle.SetTitleColor(ROOT.kBlack, "XYZ")
    ROOT.gStyle.SetLabelColor(ROOT.kBlack, "XYZ")
    ROOT.gStyle.SetAxisColor(ROOT.kBlack, "XYZ")
    ROOT.gStyle.SetTickLength(0.02, "X")
    ROOT.gStyle.SetTickLength(0.02, "Y")

    stops = array("d", [0.0, 1.0])
    red = array("d", [1.0, 0.0])
    green = array("d", [1.0, 0.0])
    blue = array("d", [1.0, 0.0])
    ROOT.TColor.CreateGradientColorTable(2, stops, red, green, blue, 256)
    ROOT.gStyle.SetNumberContours(256)


def open_histogram(root_path, histogram_path):
    ROOT = load_root()
    root_file = ROOT.TFile.Open(root_path)
    if not root_file or root_file.IsZombie():
        raise RuntimeError("Could not open ROOT file: {0}".format(root_path))

    histogram = root_file.Get(histogram_path)
    if not histogram:
        root_file.Close()
        raise RuntimeError("Could not find histogram '{0}' in {1}".format(histogram_path, root_path))
    if not histogram.InheritsFrom("TH2"):
        root_file.Close()
        raise RuntimeError("Object '{0}' in {1} is not a TH2".format(histogram_path, root_path))

    histogram.SetDirectory(0)
    return root_file, histogram


def make_linear_histogram(source):
    plot_histogram = source.Clone("{0}_linear".format(source.GetName()))
    plot_histogram.SetDirectory(0)

    x_title = source.GetXaxis().GetTitle() or "x"
    y_title = source.GetYaxis().GetTitle() or "y"
    plot_histogram.SetTitle(";{0};{1};entries".format(x_title, y_title))

    plot_histogram.SetMinimum(0.0)
    return plot_histogram


def find_minimum_positive_bin(histogram):
    minimum = None
    for ix in range(1, histogram.GetNbinsX() + 1):
        for iy in range(1, histogram.GetNbinsY() + 1):
            value = histogram.GetBinContent(ix, iy)
            if value > 0.0 and (minimum is None or value < minimum):
                minimum = value
    return minimum


def style_axes(histogram):
    x_axis = histogram.GetXaxis()
    y_axis = histogram.GetYaxis()

    x_axis.CenterTitle(True)
    y_axis.CenterTitle(True)
    x_axis.SetTitleSize(0.045)
    y_axis.SetTitleSize(0.045)
    x_axis.SetLabelSize(0.038)
    y_axis.SetLabelSize(0.038)
    x_axis.SetTitleOffset(1.05)
    y_axis.SetTitleOffset(1.18)
    x_axis.SetNdivisions(510)
    y_axis.SetNdivisions(510)


def export_plot(root_path, histogram_path, output_path, color_scale):
    ROOT = load_root()
    root_file, histogram = open_histogram(root_path, histogram_path)
    drawn_histogram = make_linear_histogram(histogram)
    style_axes(drawn_histogram)

    canvas = ROOT.TCanvas("canvas", "canvas", CANVAS_WIDTH_PIXELS, CANVAS_HEIGHT_PIXELS)
    canvas.SetCanvasSize(CANVAS_WIDTH_PIXELS, CANVAS_HEIGHT_PIXELS)
    canvas.SetFillColor(ROOT.kWhite)
    canvas.SetFrameFillColor(ROOT.kWhite)
    canvas.SetLeftMargin(float(LEFT_MARGIN_PIXELS) / CANVAS_WIDTH_PIXELS)
    canvas.SetRightMargin(float(RIGHT_MARGIN_PIXELS) / CANVAS_WIDTH_PIXELS)
    canvas.SetBottomMargin(float(BOTTOM_MARGIN_PIXELS) / CANVAS_HEIGHT_PIXELS)
    canvas.SetTopMargin(float(TOP_MARGIN_PIXELS) / CANVAS_HEIGHT_PIXELS)
    canvas.SetTicks(1, 1)
    if color_scale == "log":
        minimum_positive = find_minimum_positive_bin(drawn_histogram)
        if minimum_positive is not None:
            drawn_histogram.SetMinimum(minimum_positive)
        canvas.SetLogz(True)
    elif color_scale == "linear":
        canvas.SetLogz(False)
    else:
        raise RuntimeError("Unknown color scale: {0}".format(color_scale))

    drawn_histogram.Draw("COLZ")
    canvas.SaveAs(output_path)
    canvas.Close()
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("ROOT did not write output file: {0}".format(output_path))
    return root_file


def build_jobs(output_dir):
    expanded_jobs = []
    for year in YEARS:
        for root_template, histogram_path, output_stem_template, color_scale in SOURCE_JOBS:
            for output_format in OUTPUT_FORMATS:
                expanded_jobs.append(
                    (
                        root_template.format(year=year),
                        histogram_path,
                        os.path.join(
                            output_dir,
                            "{0}.{1}".format(output_stem_template.format(year=year), output_format),
                        ),
                        color_scale,
                    )
                )
    return expanded_jobs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export material map ROOT TH2 objects as white-background plots."
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Directory for generated plots. Default: {0}".format(OUTPUT_DIR),
    )
    parser.add_argument(
        "--job-index",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)

    jobs = build_jobs(args.output_dir)
    if args.job_index is not None:
        configure_root()
        root_path, histogram_path, output_path, color_scale = jobs[args.job_index]
        export_plot(root_path, histogram_path, output_path, color_scale)
        print(output_path)
        sys.stdout.flush()
        os._exit(0)

    for index, (_, _, output_path, _) in enumerate(jobs):
        command = [
            sys.executable,
            os.path.abspath(__file__),
            "--output-dir",
            args.output_dir,
            "--job-index",
            str(index),
        ]
        exit_code = subprocess.call(command)
        if exit_code != 0:
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                print(output_path)
                continue
            raise RuntimeError("Export failed for {0} with exit code {1}".format(output_path, exit_code))


if __name__ == "__main__":
    main()
