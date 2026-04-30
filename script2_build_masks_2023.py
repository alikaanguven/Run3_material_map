#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import ROOT


ROOT.gROOT.SetBatch(True)


WORKDIR = Path(__file__).resolve().parent
BASE_IMAGE_FOR_OVERLAY = WORKDIR / "base images" / "muon2023_material_h_sv_xy_all_base.png"
ADJUSTED_IMAGE_DIR = WORKDIR / "adjusted_images"
OUTPUT_DIR = WORKDIR / "outputs"
TEMPLATE_ROOT = Path("/users/alikaan.gueven/opencv_matmap/clean_image_workflow/histograms/muon2023_vtxmap.root")
HISTOGRAM_PATH = "MiniAODPlot/h_sv_xy_all"
OUTPUT_HISTOGRAM_NAME = "material_map"

X_MIN_CM = -60.0
X_MAX_CM =  60.0
Y_MIN_CM = -60.0
Y_MAX_CM =  60.0


@dataclass(frozen=True)
class ThresholdBand:
    inner_radius_cm: float
    outer_radius_cm: float | None
    lower_value: float
    upper_value: float | None = None
    center_offset_x_cm: float = 0.0
    center_offset_y_cm: float = 0.0


@dataclass(frozen=True)
class DenoiseBand:
    inner_radius_cm: float
    outer_radius_cm: float | None
    sigma: float
    min_connected: int


@dataclass(frozen=True)
class SpokeSuppression:
    inner_radius_cm: float
    outer_radius_cm: float | None
    polar_kernel: int = 21
    angle_bins: int = 1440


@dataclass(frozen=True)
class RadialExpansion:
    inner_radius_cm: float
    outer_radius_cm: float | None
    pixels: int
    angle_bins: int = 1440


@dataclass(frozen=True)
class ImageJobConfig:
    name: str
    image_path: Path
    threshold_steps: list[ThresholdBand]
    threshold_source: str = "raw"
    background_sigma: float = 15.0
    detail_sigma: float = 1.5
    denoise_steps: list[DenoiseBand] = field(default_factory=list)
    spoke_steps: list[SpokeSuppression] = field(default_factory=list)
    radial_expansion_steps: list[RadialExpansion] = field(default_factory=list)



@dataclass
class MaterialImage:
    image_path: Path
    values: np.ndarray
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    pixel_size_cm: float
    max_radius_cm: float

    @classmethod
    def from_image(
        cls,
        image_path: Path,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
    ) -> "MaterialImage":
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise OSError(f"Could not open image: {image_path}")

        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        values = image.astype(np.float32)
        height, width = values.shape
        pixel_size_x_cm = (x_max - x_min) / width
        pixel_size_y_cm = (y_max - y_min) / height

        if not np.isclose(pixel_size_x_cm, pixel_size_y_cm, rtol=0.0, atol=1e-9):
            raise ValueError(
                "Image aspect ratio does not match the requested x/y geometry: "
                f"{pixel_size_x_cm:.6f} cm/pixel vs {pixel_size_y_cm:.6f} cm/pixel"
            )

        y_index, x_index = np.indices(values.shape, dtype=np.float32)
        center_x = 0.5 * (width - 1)
        center_y = 0.5 * (height - 1)
        radius_cm = np.hypot(x_index - center_x, y_index - center_y) * pixel_size_x_cm

        return cls(
            image_path=image_path,
            values=values,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            pixel_size_cm=pixel_size_x_cm,
            max_radius_cm=float(radius_cm.max()),
        )

    def annulus(
        self,
        inner_radius_cm: float,
        outer_radius_cm: float | None,
        center_offset_x_cm: float = 0.0,
        center_offset_y_cm: float = 0.0,
    ) -> np.ndarray:
        outer_radius_cm = self.max_radius_cm if outer_radius_cm is None else outer_radius_cm

        y_index, x_index = np.indices(self.values.shape, dtype=np.float32)
        center_x = 0.5 * (self.values.shape[1] - 1) + center_offset_x_cm / self.pixel_size_cm
        center_y = 0.5 * (self.values.shape[0] - 1) - center_offset_y_cm / self.pixel_size_cm
        radius_cm = np.hypot(x_index - center_x, y_index - center_y) * self.pixel_size_cm
        return (radius_cm >= inner_radius_cm) & (radius_cm < outer_radius_cm)

    def base_image(self) -> np.ndarray:
        return cv2.normalize(self.values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def write_root_mask(
    mask: np.ndarray,
    output_root: Path,
    template_root: Path,
    histogram_path: str,
    output_histogram_name: str = OUTPUT_HISTOGRAM_NAME,
) -> None:
    root_file = ROOT.TFile.Open(str(template_root))
    histogram = root_file.Get(histogram_path)

    nx = histogram.GetXaxis().GetNbins()
    ny = histogram.GetYaxis().GetNbins()
    root_mask = np.flipud((mask > 0).astype(np.float32))

    output_file = ROOT.TFile(str(output_root), "RECREATE")
    output_hist = histogram.Clone(output_histogram_name)
    output_hist.SetName(output_histogram_name)
    output_hist.SetTitle(output_histogram_name)
    output_hist.Reset("ICES")

    for iy in range(ny):
        for ix in range(nx):
            output_hist.SetBinContent(ix + 1, iy + 1, float(root_mask[iy, ix]))

    output_hist.Write()
    output_file.Close()
    root_file.Close()


class RegionMaskBuilder:
    def __init__(self, config: ImageJobConfig):
        self.config = config
        self.material_image = MaterialImage.from_image(
            image_path=config.image_path,
            x_min=X_MIN_CM,
            x_max=X_MAX_CM,
            y_min=Y_MIN_CM,
            y_max=Y_MAX_CM,
        )
        self.background = cv2.GaussianBlur(
            self.material_image.values,
            (0, 0),
            sigmaX=self.config.background_sigma,
            sigmaY=self.config.background_sigma,
        )
        residual = (self.material_image.values - self.background) / np.sqrt(self.background + 1e-6)
        self.gaussian_residual = cv2.GaussianBlur(
            residual,
            (0, 0),
            sigmaX=self.config.detail_sigma,
            sigmaY=self.config.detail_sigma,
        )
        if self.config.threshold_source == "gaussian_residual":
            self.threshold_values = self.gaussian_residual
        else:
            self.threshold_values = self.material_image.values
        self.mask = np.zeros(self.material_image.values.shape, dtype=np.uint8)
        self.operations: list[str] = []
        self.threshold_masks: list[tuple[str, np.ndarray]] = []

    def build(self) -> "RegionMaskBuilder":
        for step in self.config.threshold_steps:
            self.apply_threshold(step)

        for step in self.config.spoke_steps:
            self.suppress_spokes(step)

        for step in self.config.radial_expansion_steps:
            self.expand_radially(step)

        for step in self.config.denoise_steps:
            self.denoise(step)

        return self

    def apply_threshold(self, step: ThresholdBand) -> None:
        region = self.material_image.annulus(
            step.inner_radius_cm,
            step.outer_radius_cm,
            center_offset_x_cm=step.center_offset_x_cm,
            center_offset_y_cm=step.center_offset_y_cm,
        )
        keep = region & (self.threshold_values > step.lower_value)
        if step.upper_value is not None:
            keep &= self.threshold_values < step.upper_value

        self.mask[keep] = 255
        operation = (
            f"threshold({step.inner_radius_cm:.2f}, {self._label_radius(step.outer_radius_cm)}, "
            f"lower_value={step.lower_value:.2f}, source={self.config.threshold_source}"
        )
        if step.upper_value is not None:
            operation += f", upper_value={step.upper_value:.2f}"
        if step.center_offset_x_cm != 0.0 or step.center_offset_y_cm != 0.0:
            operation += (
                f", center_offset_x_cm={step.center_offset_x_cm:.2f}, "
                f"center_offset_y_cm={step.center_offset_y_cm:.2f}"
            )
        operation += ")"
        self.operations.append(operation)
        self.threshold_masks.append((operation, keep.astype(np.uint8) * 255))

    def suppress_spokes(self, step: SpokeSuppression) -> None:
        outer_radius_cm = self._resolve_outer_radius(step.outer_radius_cm)
        region = self.material_image.annulus(step.inner_radius_cm, outer_radius_cm)
        local_mask = np.where(region, self.mask, 0)

        if not np.any(local_mask):
            self.operations.append(
                f"suppress_spokes({step.inner_radius_cm:.2f}, {outer_radius_cm:.2f}, polar_kernel={step.polar_kernel}) skipped"
            )
            return

        center_x = 0.5 * (self.mask.shape[1] - 1)
        center_y = 0.5 * (self.mask.shape[0] - 1)
        polar_radius_pixels = min(center_x, center_y)
        polar = cv2.warpPolar(
            local_mask,
            (step.angle_bins, int(polar_radius_pixels)),
            (center_x, center_y),
            polar_radius_pixels,
            cv2.WARP_POLAR_LINEAR,
        )
        polar_kernel_shape = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(3, step.polar_kernel)))
        polar_clean = cv2.morphologyEx(polar, cv2.MORPH_OPEN, polar_kernel_shape)
        cartesian_clean = cv2.warpPolar(
            polar_clean,
            (self.mask.shape[1], self.mask.shape[0]),
            (center_x, center_y),
            polar_radius_pixels,
            cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP,
        )
        cartesian_clean = (cartesian_clean > 0).astype(np.uint8) * 255
        self.mask = np.where(region, cartesian_clean, self.mask).astype(np.uint8)
        self.operations.append(
            f"suppress_spokes({step.inner_radius_cm:.2f}, {outer_radius_cm:.2f}, polar_kernel={max(3, step.polar_kernel)})"
        )

    def denoise(self, step: DenoiseBand) -> None:
        outer_radius_cm = self._resolve_outer_radius(step.outer_radius_cm)
        region = self.material_image.annulus(step.inner_radius_cm, outer_radius_cm)
        local_mask = np.where(region, self.mask, 0).astype(np.uint8)

        if step.sigma > 0:
            local_float = cv2.GaussianBlur(
                (local_mask > 0).astype(np.float32),
                (0, 0),
                sigmaX=step.sigma,
                sigmaY=step.sigma,
            )
            local_mask = (local_float > 0.5).astype(np.uint8) * 255

        local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_OPEN, self._kernel(3))
        local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_CLOSE, self._kernel(3))
        local_mask = np.where(region, local_mask, 0).astype(np.uint8)

        filtered = np.zeros_like(local_mask)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(local_mask, connectivity=8)
        for label in range(1, n_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= step.min_connected:
                filtered[labels == label] = 255

        self.mask = np.where(region, filtered, self.mask).astype(np.uint8)
        self.operations.append(
            f"denoise({step.inner_radius_cm:.2f}, {outer_radius_cm:.2f}, sigma={step.sigma:.2f}, min_connected={step.min_connected})"
        )

    def expand_radially(self, step: RadialExpansion) -> None:
        outer_radius_cm = self._resolve_outer_radius(step.outer_radius_cm)
        region = self.material_image.annulus(step.inner_radius_cm, outer_radius_cm)
        local_mask = np.where(region, self.mask, 0)

        if not np.any(local_mask):
            self.operations.append(
                f"expand_radially({step.inner_radius_cm:.2f}, {outer_radius_cm:.2f}, pixels={step.pixels}) skipped"
            )
            return

        center_x = 0.5 * (self.mask.shape[1] - 1)
        center_y = 0.5 * (self.mask.shape[0] - 1)
        polar_radius_pixels = min(center_x, center_y)
        polar = cv2.warpPolar(
            local_mask,
            (step.angle_bins, int(polar_radius_pixels)),
            (center_x, center_y),
            polar_radius_pixels,
            cv2.WARP_POLAR_LINEAR,
        )
        radial_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, 2 * step.pixels + 1)))
        polar_expanded = cv2.dilate(polar, radial_kernel)
        cartesian_expanded = cv2.warpPolar(
            polar_expanded,
            (self.mask.shape[1], self.mask.shape[0]),
            (center_x, center_y),
            polar_radius_pixels,
            cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP,
        )
        cartesian_expanded = (cartesian_expanded > 0).astype(np.uint8) * 255
        self.mask = np.where(region, cartesian_expanded, self.mask).astype(np.uint8)
        self.operations.append(
            f"expand_radially({step.inner_radius_cm:.2f}, {outer_radius_cm:.2f}, pixels={step.pixels})"
        )

    def overlay(self) -> np.ndarray:
        overlay = cv2.applyColorMap(self.material_image.base_image(), cv2.COLORMAP_INFERNO)
        highlighted = overlay.copy()
        highlighted[self.mask > 0] = np.array([0, 220, 0], dtype=np.uint8)
        overlay = cv2.addWeighted(overlay, 0.75, highlighted, 0.25, 0.0)
        cv2.drawContours(overlay, self.contours(), -1, (0, 255, 255), 1)
        return overlay

    def threshold_image(self) -> np.ndarray:
        return cv2.normalize(self.threshold_values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    def contours(self) -> list[np.ndarray]:
        contours, _ = cv2.findContours(self.mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        return contours

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)

        mask_path = output_dir / f"{self.config.name}_mask.png"
        root_mask_path = output_dir / f"{self.config.name}_mask.root"
        overlay_path = output_dir / f"{self.config.name}_overlay.png"
        base_path = output_dir / f"{self.config.name}_base.png"
        threshold_image_path = output_dir / f"{self.config.name}_threshold_source.png"
        summary_path = output_dir / f"{self.config.name}_summary.txt"

        cv2.imwrite(str(mask_path), self.mask)
        write_root_mask(self.mask, root_mask_path, TEMPLATE_ROOT, HISTOGRAM_PATH)
        cv2.imwrite(str(overlay_path), self.overlay())
        cv2.imwrite(str(base_path), self.material_image.base_image())
        cv2.imwrite(str(threshold_image_path), self.threshold_image())

        threshold_paths = []
        for index, (operation, threshold_mask) in enumerate(self.threshold_masks, start=1):
            threshold_path = output_dir / f"{self.config.name}_threshold_{index:02d}.png"
            cv2.imwrite(str(threshold_path), threshold_mask)
            threshold_paths.append((operation, threshold_path))

        selected_pixels = int(np.count_nonzero(self.mask))
        with summary_path.open("w", encoding="ascii") as handle:
            handle.write(f"input_image: {self.config.image_path.resolve()}\n")
            handle.write(f"threshold_source: {self.config.threshold_source}\n")
            handle.write(f"background_sigma: {self.config.background_sigma:.2f}\n")
            handle.write(f"detail_sigma: {self.config.detail_sigma:.2f}\n")
            handle.write(f"pixel_size_cm: {self.material_image.pixel_size_cm:.6f}\n")
            handle.write(f"selected_pixels: {selected_pixels}\n")
            handle.write(f"selected_fraction: {selected_pixels / self.mask.size:.6f}\n")
            handle.write(f"contours: {len(self.contours())}\n")
            handle.write(f"root_mask: {root_mask_path.name}\n")
            handle.write("operations:\n")
            for operation in self.operations:
                handle.write(f"  {operation}\n")
            handle.write("threshold_outputs:\n")
            for operation, threshold_path in threshold_paths:
                handle.write(f"  {operation} -> {threshold_path.name}\n")

    def _resolve_outer_radius(self, outer_radius_cm: float | None) -> float:
        return self.material_image.max_radius_cm if outer_radius_cm is None else outer_radius_cm

    def _label_radius(self, outer_radius_cm: float | None) -> str:
        if outer_radius_cm is None:
            return "max_radius"
        return f"{outer_radius_cm:.2f}"

    @staticmethod
    def _kernel(size: int) -> np.ndarray:
        size = max(1, int(size))
        if size % 2 == 0:
            size += 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


class MaskMerger:
    def __init__(self, region_builders: list[RegionMaskBuilder], overlay_image_path: Path):
        self.region_builders = region_builders
        self.overlay_image_path = overlay_image_path
        self.merged_mask = self._merge_masks()

    def _merge_masks(self) -> np.ndarray:
        merged_mask = np.zeros_like(self.region_builders[0].mask)
        for builder in self.region_builders:
            if builder.mask.shape != merged_mask.shape:
                raise ValueError("All region masks must share the same shape before merging.")
            merged_mask = np.maximum(merged_mask, builder.mask)
        return merged_mask

    def overlay(self) -> np.ndarray:
        image = cv2.imread(str(self.overlay_image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise OSError(f"Could not open overlay image: {self.overlay_image_path}")

        if image.ndim == 2:
            overlay = cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)
        else:
            overlay = image.copy()

        if overlay.shape[:2] != self.merged_mask.shape:
            raise ValueError("The overlay base image shape does not match the merged mask shape.")

        highlighted = overlay.copy()
        highlighted[self.merged_mask > 0] = np.array([0, 220, 0], dtype=np.uint8)
        overlay = cv2.addWeighted(overlay, 0.75, highlighted, 0.25, 0.0)
        contours, _ = cv2.findContours(self.merged_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)
        return overlay

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)

        merged_mask_path = output_dir / "merged_mask.png"
        merged_root_mask_path = output_dir / "merged_mask.root"
        merged_overlay_path = output_dir / "merged_overlay.png"
        merged_summary_path = output_dir / "merged_summary.txt"

        cv2.imwrite(str(merged_mask_path), self.merged_mask)
        write_root_mask(self.merged_mask, merged_root_mask_path, TEMPLATE_ROOT, HISTOGRAM_PATH)
        cv2.imwrite(str(merged_overlay_path), self.overlay())

        selected_pixels = int(np.count_nonzero(self.merged_mask))
        with merged_summary_path.open("w", encoding="ascii") as handle:
            handle.write(f"overlay_image: {self.overlay_image_path.resolve()}\n")
            handle.write(f"selected_pixels: {selected_pixels}\n")
            handle.write(f"selected_fraction: {selected_pixels / self.merged_mask.size:.6f}\n")
            handle.write(f"root_mask: {merged_root_mask_path.name}\n")
            handle.write("regions:\n")
            for builder in self.region_builders:
                handle.write(f"  {builder.config.name}: {builder.config.image_path.resolve()}\n")


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_JOBS = [
    ImageJobConfig(
        name="inner_layers",
        image_path=ADJUSTED_IMAGE_DIR / "muon2023_L0-3.png",
        threshold_steps=[
            ThresholdBand(2.1, 2.4, 100, center_offset_x_cm=0.1, center_offset_y_cm=-0.2),
            ThresholdBand(2.6, 3.5, 100, center_offset_x_cm=0.1, center_offset_y_cm=-0.1),
            ThresholdBand(6.0, 7.6, 80),
            ThresholdBand(10.2, 12.0, 80),
            ThresholdBand(12.0, 16.6, 80),
        ],
        radial_expansion_steps=[
            RadialExpansion(2.1, 16.6, pixels=3),
        ],
    ),
    ImageJobConfig(
        name="support_structures",
        image_path=ADJUSTED_IMAGE_DIR / "muon2023_L3+.png",
        threshold_source="gaussian_residual",
        background_sigma=15.0,
        detail_sigma=3.0,
        threshold_steps=[
            ThresholdBand(16.6, 19.00, 1.30),
            ThresholdBand(19.00, 22.50, 1.70),
        ],
        denoise_steps=[
            # DenoiseBand(16.6, 19.00, 0.8,  8),
            DenoiseBand(19.00, 22.50, 0.8, 70),
        ],
    ),
    ImageJobConfig(
        name="outer_layers",
        image_path=BASE_IMAGE_FOR_OVERLAY,
        threshold_source="gaussian_residual",
        background_sigma=15.0,
        detail_sigma=3.0,
        threshold_steps=[
            # ThresholdBand(16.6, 20.0, 1.0),
            ThresholdBand(22.50, 60.0, 0.25),
            ThresholdBand(60.0, None, 255),
        ],
        denoise_steps=[
            # DenoiseBand(16.0, 20.0, 0.8, 8),
            DenoiseBand(22.50, 60.0, 0.8, 70),
        ],
    ),
]

region_builders = [RegionMaskBuilder(config).build() for config in IMAGE_JOBS]
for region_builder in region_builders:
    region_builder.save(OUTPUT_DIR)

MaskMerger(region_builders, BASE_IMAGE_FOR_OVERLAY).save(OUTPUT_DIR)
