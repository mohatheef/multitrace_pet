"""3D Slicer scripted module: ResidualFDGExplorer.

Research demo only — synthetic phantom data only.
Simplified analytical model of [18F]FDG residual activity in [18F]SiFAlin-TATE PET;
not full scanner physics.
"""

from __future__ import annotations

import csv
import os
import sys

import ctk
import numpy as np
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleWidget,
)

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import physics  # noqa: E402


class ResidualFDGExplorer(ScriptedLoadableModule):
    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.parent.title = "Residual FDG Explorer"
        self.parent.categories = ["Examples", "Nuclear Medicine"]
        self.parent.dependencies = []
        self.parent.contributors = ["Research Demo (Synthetic Data Only)"]
        self.parent.helpText = (
            "Demonstrates how leftover [18F]FDG affects a subsequent [18F]SiFAlin-TATE PET scan "
            "when the inter-scan delay is shortened, and when simple subtraction fails.\n\n"
            "Note: This is a simplified analytical simulation (not scanner physics) using synthetic phantom data."
        )
        self.parent.acknowledgementText = "Research & educational demo only. Synthetic data only."


class DelayErrorPlotWidget(qt.QWidget):
    """Lightweight Qt vector plot of lesion SUVmean error vs delay (uncorrected vs corrected)."""

    COLORS = {
        "A": qt.QColor(31, 119, 180),
        "B": qt.QColor(44, 160, 44),
        "C": qt.QColor(148, 103, 189),
        "D": qt.QColor(214, 39, 40),
    }

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(210)
        self._sweep: dict[str, object] | None = None
        self._current_delay_h: float = 4.2

    def set_data(self, sweep: dict[str, object], current_delay_h: float) -> None:
        self._sweep = sweep
        self._current_delay_h = float(current_delay_h)
        self.update()

    def paintEvent(self, event) -> None:
        painter = qt.QPainter(self)
        painter.setRenderHint(qt.QPainter.Antialiasing)
        rect = self.rect
        painter.fillRect(rect, qt.QColor(250, 250, 252))

        if not self._sweep:
            return

        delays = self._sweep["delays_h"]
        uncorr = self._sweep["uncorrected"]
        corr = self._sweep["corrected"]

        all_vals = [0.0]
        for name in self.COLORS:
            all_vals.extend(uncorr[name])
            all_vals.extend(corr[name])
        y_min = min(all_vals)
        y_max = max(all_vals)
        pad = max(0.25, 0.1 * (y_max - y_min))
        y_min -= pad
        y_max += pad

        left, right, top, bottom = 48, 14, 24, 30
        pw = max(10, rect.width() - left - right)
        ph = max(10, rect.height() - top - bottom)

        x_min, x_max = delays[0], delays[-1]

        def map_x(val: float) -> float:
            return left + (val - x_min) / (x_max - x_min) * pw

        def map_y(val: float) -> float:
            return top + (1.0 - (val - y_min) / (y_max - y_min)) * ph

        # Axes & zero line
        painter.setPen(qt.QPen(qt.QColor(180, 180, 185), 1))
        painter.drawRect(left, top, pw, ph)
        y0 = map_y(0.0)
        painter.setPen(qt.QPen(qt.QColor(130, 130, 135), 1, qt.Qt.DotLine))
        painter.drawLine(qt.QPointF(left, y0), qt.QPointF(left + pw, y0))

        # Current delay marker
        xc = map_x(self._current_delay_h)
        painter.setPen(qt.QPen(qt.QColor(80, 80, 80), 1, qt.Qt.DashDotLine))
        painter.drawLine(qt.QPointF(xc, top), qt.QPointF(xc, top + ph))

        # Curves: dashed = uncorrected, solid = corrected
        for name, color in self.COLORS.items():
            # Uncorrected
            pen_u = qt.QPen(color, 1.5, qt.Qt.DashLine)
            painter.setPen(pen_u)
            for i in range(len(delays) - 1):
                painter.drawLine(
                    qt.QPointF(map_x(delays[i]), map_y(uncorr[name][i])),
                    qt.QPointF(map_x(delays[i + 1]), map_y(uncorr[name][i + 1])),
                )
            # Corrected
            pen_c = qt.QPen(color, 2.0, qt.Qt.SolidLine)
            painter.setPen(pen_c)
            for i in range(len(delays) - 1):
                painter.drawLine(
                    qt.QPointF(map_x(delays[i]), map_y(corr[name][i])),
                    qt.QPointF(map_x(delays[i + 1]), map_y(corr[name][i + 1])),
                )

        # Labels
        painter.setPen(qt.QColor(30, 30, 35))
        font = painter.font()
        font.setPointSize(9)
        painter.setFont(font)
        painter.drawText(left, 16, "Lesion SUV Error vs Delay (dashed=Uncorrected, solid=Corrected)")
        painter.drawText(left, rect.height() - 8, f"{x_min:.1f} h")
        painter.drawText(left + pw // 2 - 22, rect.height() - 8, "Delay (h)")
        painter.drawText(left + pw - 28, rect.height() - 8, f"{x_max:.1f} h")
        painter.drawText(4, top + 10, f"{y_max:+.1f}")
        painter.drawText(4, top + ph, f"{y_min:+.1f}")

        # Legend
        lx = left + 8
        ly = top + 14
        for name, color in self.COLORS.items():
            painter.setPen(qt.QPen(color, 2))
            painter.drawLine(lx, ly - 4, lx + 12, ly - 4)
            painter.setPen(qt.QColor(30, 30, 35))
            painter.drawText(lx + 15, ly, name)
            lx += 36


class ResidualFDGExplorerWidget(ScriptedLoadableModuleWidget):
    TABLE_HEADERS = (
        "Lesion",
        "True SUV",
        "Mixed SUV",
        "Corr SUV",
        "Mixed %Err",
        "Corr %Err",
        "True TLR",
        "Mixed TLR",
        "Corr TLR",
        "True Call",
        "Mixed Call",
        "Corr Call",
    )

    def setup(self) -> None:
        super().setup()
        self.logic = ResidualFDGExplorerLogic()
        self._updating_ui = False
        self._last_res: dict[str, object] | None = None

        banner = qt.QLabel(
            "<b>Research Demo Only (Synthetic Data)</b>: Simplified analytical model, not scanner physics."
        )
        banner.setWordWrap(True)
        self.layout.addWidget(banner)

        # --- Controls ---
        controlsBox = ctk.ctkCollapsibleButton()
        controlsBox.text = "Simulation Controls"
        self.layout.addWidget(controlsBox)
        form = qt.QFormLayout(controlsBox)

        self.delaySlider = ctk.ctkSliderWidget()
        self.delaySlider.singleStep = 0.05
        self.delaySlider.minimum = 1.0
        self.delaySlider.maximum = 4.2
        self.delaySlider.value = 4.2
        self.delaySlider.decimals = 2
        self.delaySlider.suffix = " h"
        self.delaySlider.setToolTip("Wait time from end of FDG scan to TATE injection (1.0–4.2 h).")
        form.addRow("Delay (end FDG -> TATE inj):", self.delaySlider)

        self.doseCombo = qt.QComboBox()
        self.doseCombo.addItem("0.5 MBq/kg", 0.5)
        self.doseCombo.addItem("0.25 MBq/kg", 0.25)
        form.addRow("FDG dose:", self.doseCombo)

        self.gSlider = ctk.ctkSliderWidget()
        self.gSlider.singleStep = 0.05
        self.gSlider.minimum = 0.7
        self.gSlider.maximum = 1.3
        self.gSlider.value = 1.0
        self.gSlider.decimals = 2
        self.gSlider.setToolTip("True FDG uptake change factor g between scans (correction assumes g=1).")
        form.addRow("Uptake change (g):", self.gSlider)

        shiftRow = qt.QHBoxLayout()
        self.shiftSlider = ctk.ctkSliderWidget()
        self.shiftSlider.singleStep = 0.5
        self.shiftSlider.minimum = 0.0
        self.shiftSlider.maximum = 10.0
        self.shiftSlider.value = 0.0
        self.shiftSlider.decimals = 1
        self.shiftSlider.suffix = " mm"
        self.shiftSlider.setToolTip("Misalignment applied only to the FDG image used for subtraction.")
        shiftRow.addWidget(self.shiftSlider)

        self.shiftAxisCombo = qt.QComboBox()
        self.shiftAxisCombo.addItem("X (L-R)", 2)
        self.shiftAxisCombo.addItem("Y (A-P)", 1)
        self.shiftAxisCombo.addItem("Z (S-I)", 0)
        shiftRow.addWidget(self.shiftAxisCombo)
        form.addRow("Misalignment:", shiftRow)

        self.noiseOffCheckBox = qt.QCheckBox("Turn noise off (noise-free)")
        self.noiseOffCheckBox.setChecked(False)
        noiseRow = qt.QHBoxLayout()
        noiseRow.addWidget(self.noiseOffCheckBox)
        noiseRow.addWidget(qt.QLabel("Seed:"))
        self.seedSpinBox = qt.QSpinBox()
        self.seedSpinBox.setRange(0, 99999999)
        self.seedSpinBox.setValue(physics.DEFAULT_RANDOM_SEED)
        noiseRow.addWidget(self.seedSpinBox)
        form.addRow("Noise:", noiseRow)

        buttonRow = qt.QHBoxLayout()
        self.resetButton = qt.QPushButton("Reset")
        self.screenshotButton = qt.QPushButton("Save screenshot")
        self.exportCsvButton = qt.QPushButton("Export CSV")
        buttonRow.addWidget(self.resetButton)
        buttonRow.addWidget(self.screenshotButton)
        buttonRow.addWidget(self.exportCsvButton)
        form.addRow(buttonRow)

        # --- Physics readout ---
        self.physicsLabel = qt.QLabel("dt = -- min | r = --")
        self.physicsLabel.setStyleSheet("font-weight: bold; padding: 4px 0px;")
        self.layout.addWidget(self.physicsLabel)

        # --- Lesion metrics table ---
        tableBox = ctk.ctkCollapsibleButton()
        tableBox.text = "Lesion Metrics (Click a row to jump slices to lesion)"
        self.layout.addWidget(tableBox)
        tableLayout = qt.QVBoxLayout(tableBox)

        self.lesionTable = qt.QTableWidget(len(physics.LESION_SPECS), len(self.TABLE_HEADERS))
        self.lesionTable.setHorizontalHeaderLabels(self.TABLE_HEADERS)
        self.lesionTable.verticalHeader().setVisible(False)
        self.lesionTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.lesionTable.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.lesionTable.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.lesionTable.horizontalHeader().setStretchLastSection(True)
        self.lesionTable.setMinimumHeight(165)
        tableLayout.addWidget(self.lesionTable)

        # --- Plot ---
        plotBox = ctk.ctkCollapsibleButton()
        plotBox.text = "Lesion SUV Error vs Delay"
        self.layout.addWidget(plotBox)
        plotLayout = qt.QVBoxLayout(plotBox)
        self.plotWidget = DelayErrorPlotWidget()
        plotLayout.addWidget(self.plotWidget)

        self.layout.addStretch(1)

        # Connect signals
        self.delaySlider.valueChanged.connect(self.onParametersChanged)
        self.doseCombo.currentIndexChanged.connect(self.onParametersChanged)
        self.gSlider.valueChanged.connect(self.onParametersChanged)
        self.shiftSlider.valueChanged.connect(self.onParametersChanged)
        self.shiftAxisCombo.currentIndexChanged.connect(self.onParametersChanged)
        self.noiseOffCheckBox.toggled.connect(self.onParametersChanged)
        self.seedSpinBox.valueChanged.connect(self.onParametersChanged)
        self.resetButton.clicked.connect(self.onReset)
        self.screenshotButton.clicked.connect(self.onSaveScreenshot)
        self.exportCsvButton.clicked.connect(self.onExportCsv)
        self.lesionTable.cellClicked.connect(self.onLesionRowClicked)

        # Initial update
        self.onParametersChanged()

    def onReset(self) -> None:
        self._updating_ui = True
        try:
            self.delaySlider.value = 4.2
            self.doseCombo.setCurrentIndex(0)
            self.gSlider.value = 1.0
            self.shiftSlider.value = 0.0
            self.shiftAxisCombo.setCurrentIndex(0)
            self.noiseOffCheckBox.setChecked(False)
            self.seedSpinBox.setValue(physics.DEFAULT_RANDOM_SEED)
        finally:
            self._updating_ui = False
        self.onParametersChanged()

    def current_params(self) -> dict[str, object]:
        return {
            "delay_h": float(self.delaySlider.value),
            "dose_f_mbq_per_kg": float(self.doseCombo.currentData),
            "g": float(self.gSlider.value),
            "shift_mm": float(self.shiftSlider.value),
            "shift_axis": int(self.shiftAxisCombo.currentData),
            "noise_enabled": not self.noiseOffCheckBox.isChecked(),
            "seed": int(self.seedSpinBox.value),
        }

    def onParametersChanged(self, *_args) -> None:
        if self._updating_ui:
            return
        params = self.current_params()
        res = self.logic.update_volumes(**params)
        self._last_res = res
        self.physicsLabel.setText(
            f"dt = {res['dt_min']:.1f} min  |  r = {res['r']:.4f}  "
            f"(dose={params['dose_f_mbq_per_kg']:.2f} MBq/kg, g={params['g']:.2f}, "
            f"shift={params['shift_mm']:.1f} mm)"
        )
        self._populate_table(res["lesion_rows"])
        self.plotWidget.set_data(res["delay_sweep"], params["delay_h"])

    def onLesionRowClicked(self, row_idx: int, _col_idx: int) -> None:
        if 0 <= row_idx < len(physics.LESION_SPECS):
            lesion_name = physics.LESION_SPECS[row_idx][0]
            self.logic.jump_to_lesion(lesion_name)

    def onSaveScreenshot(self) -> None:
        default_path = os.path.expanduser("~/Desktop/ResidualFDGExplorer_screenshot.png")
        path = qt.QFileDialog.getSaveFileName(
            self.parent, "Save Screenshot", default_path, "PNG Images (*.png)"
        )
        if path:
            self.save_screenshot(path)

    def save_screenshot(self, path: str) -> bool:
        mw = slicer.util.mainWindow()
        if mw is None:
            return False
        pixmap = mw.grab()
        return bool(pixmap.save(path, "PNG"))

    def onExportCsv(self) -> None:
        default_path = os.path.expanduser("~/Desktop/ResidualFDGExplorer_metrics.csv")
        path = qt.QFileDialog.getSaveFileName(
            self.parent, "Export Lesion Metrics CSV", default_path, "CSV Files (*.csv)"
        )
        if path and self._last_res is not None:
            self.logic.export_csv(path, self.current_params(), self._last_res)

    def _populate_table(self, rows: list[dict[str, object]]) -> None:
        mismatch_bg = qt.QColor(255, 190, 190)
        mismatch_fg = qt.QColor(140, 0, 0)

        for r_idx, row in enumerate(rows):
            vals = (
                f"{row['lesion']} ({row['diameter_mm']:.0f}mm)",
                f"{row['true_suvmean']:.2f}",
                f"{row['mixed_suvmean']:.2f}",
                f"{row['corrected_suvmean']:.2f}",
                f"{row['mixed_pct_err']:+.1f}%",
                f"{row['corrected_pct_err']:+.1f}%",
                f"{row['true_tlr']:.2f}",
                f"{row['mixed_tlr']:.2f}",
                f"{row['corrected_tlr']:.2f}",
                str(row["true_call"]),
                str(row["mixed_call"]),
                str(row["corrected_call"]),
            )
            for c_idx, text in enumerate(vals):
                item = qt.QTableWidgetItem(text)
                item.setTextAlignment(qt.Qt.AlignCenter)
                if c_idx == 10 and row["mixed_mismatch"]:
                    item.setBackground(mismatch_bg)
                    item.setForeground(mismatch_fg)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                elif c_idx == 11 and row["corrected_mismatch"]:
                    item.setBackground(mismatch_bg)
                    item.setForeground(mismatch_fg)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.lesionTable.setItem(r_idx, c_idx, item)
        self.lesionTable.resizeColumnsToContents()


class ResidualFDGExplorerLogic(ScriptedLoadableModuleLogic):
    VOLUME_SPECS = (
        ("TATE_Truth", "tate_truth_suv"),
        ("FDG", "fdg_suv"),
        ("Mixed", "mixed_suv"),
        ("Corrected", "corrected_suv"),
        ("Error", "error_suv"),
    )

    def __init__(self) -> None:
        super().__init__()
        self._fdg_true_suv: np.ndarray | None = None
        self._tate_true_suv: np.ndarray | None = None
        self._masks: dict[str, np.ndarray] | None = None

    def ensure_phantom(self) -> None:
        if self._fdg_true_suv is None or self._tate_true_suv is None or self._masks is None:
            self._fdg_true_suv, self._tate_true_suv, self._masks = physics.build_true_suv_volumes()

    @staticmethod
    def _get_or_create_volume(node_name: str) -> slicer.vtkMRMLScalarVolumeNode:
        node = slicer.mrmlScene.GetFirstNodeByName(node_name)
        if node is None or not isinstance(node, slicer.vtkMRMLScalarVolumeNode):
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", node_name)
        node.SetSpacing(physics.VOXEL_SIZE_MM, physics.VOXEL_SIZE_MM, physics.VOXEL_SIZE_MM)
        node.SetOrigin(0.0, 0.0, 0.0)
        return node

    @staticmethod
    def _set_volume_window(node: slicer.vtkMRMLScalarVolumeNode, window: float, level: float) -> None:
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
        if display is not None:
            display.AutoWindowLevelOff()
            display.SetWindow(window)
            display.SetLevel(level)

    def update_volumes(
        self,
        delay_h: float = 4.2,
        dose_f_mbq_per_kg: float = 0.5,
        g: float = 1.0,
        shift_mm: float = 0.0,
        shift_axis: int = 2,
        noise_enabled: bool = True,
        seed: int = physics.DEFAULT_RANDOM_SEED,
    ) -> dict[str, object]:
        self.ensure_phantom()
        sim = physics.simulate_volumes(
            self._fdg_true_suv,
            self._tate_true_suv,
            self._masks,
            delay_h=delay_h,
            dose_f_mbq_per_kg=dose_f_mbq_per_kg,
            g=g,
            shift_mm=shift_mm,
            shift_axis=shift_axis,
            noise_enabled=noise_enabled,
            seed=seed,
        )

        nodes: dict[str, slicer.vtkMRMLScalarVolumeNode] = {}
        for node_name, key in self.VOLUME_SPECS:
            node = self._get_or_create_volume(node_name)
            slicer.util.updateVolumeFromArray(node, sim[key].astype(np.float32))
            nodes[node_name] = node

        # Same window/level for TATE_Truth, Mixed, and Corrected (0 to 20 SUV).
        for name in ("TATE_Truth", "Mixed", "Corrected"):
            self._set_volume_window(nodes[name], window=20.0, level=10.0)
        self._set_volume_window(nodes["FDG"], window=20.0, level=10.0)
        self._set_volume_window(nodes["Error"], window=6.0, level=0.0)

        self._show_in_slice_views(nodes)
        sim["nodes"] = nodes
        sim["masks"] = self._masks
        sim["lesion_rows"] = physics.compute_lesion_metrics(sim, self._masks)
        sim["delay_sweep"] = physics.compute_delay_sweep_errors(
            self._fdg_true_suv,
            self._tate_true_suv,
            self._masks,
            dose_f_mbq_per_kg=dose_f_mbq_per_kg,
            g=g,
            shift_mm=shift_mm,
            shift_axis=shift_axis,
        )
        return sim

    @staticmethod
    def _show_in_slice_views(nodes: dict[str, slicer.vtkMRMLScalarVolumeNode]) -> None:
        lm = slicer.app.layoutManager()
        if lm is None:
            return
        mapping = (("Red", "Mixed"), ("Yellow", "Corrected"), ("Green", "TATE_Truth"))
        for slice_name, vol_name in mapping:
            widget = lm.sliceWidget(slice_name)
            if widget is not None:
                comp = widget.mrmlSliceCompositeNode()
                comp.SetBackgroundVolumeID(nodes[vol_name].GetID())
                widget.sliceLogic().FitSliceToAll()

    def jump_to_lesion(self, lesion_name: str) -> None:
        """Jump all slice views to the center of the requested lesion."""
        node = slicer.mrmlScene.GetFirstNodeByName("TATE_Truth")
        if node is None:
            return
        spec_map = {spec[0]: spec[4] for spec in physics.LESION_SPECS}
        if lesion_name not in spec_map:
            return
        dz, dy, dx = spec_map[lesion_name]
        half_shape = np.array(physics.PHANTOM_SHAPE, dtype=np.float64) * 0.5
        ijk = [
            float(half_shape[2] + dx / physics.VOXEL_SIZE_MM),
            float(half_shape[1] + dy / physics.VOXEL_SIZE_MM),
            float(half_shape[0] + dz / physics.VOXEL_SIZE_MM),
            1.0,
        ]
        ijk_to_ras = vtk.vtkMatrix4x4()
        node.GetIJKToRASMatrix(ijk_to_ras)
        ras = ijk_to_ras.MultiplyPoint(ijk)
        slicer.vtkMRMLSliceNode.JumpAllSlices(
            slicer.mrmlScene, ras[0], ras[1], ras[2], slicer.vtkMRMLSliceNode.CenteredJumpSlice
        )

    @staticmethod
    def export_csv(path: str, params: dict[str, object], res: dict[str, object]) -> None:
        fieldnames = [
            "delay_h",
            "dt_min",
            "r",
            "dose_f_mbq_per_kg",
            "g",
            "shift_mm",
            "noise_enabled",
            "lesion",
            "diameter_mm",
            "profile",
            "true_suvmean",
            "mixed_suvmean",
            "corrected_suvmean",
            "mixed_pct_err",
            "corrected_pct_err",
            "true_tlr",
            "mixed_tlr",
            "corrected_tlr",
            "true_call",
            "mixed_call",
            "corrected_call",
            "mixed_mismatch",
            "corrected_mismatch",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in res["lesion_rows"]:
                out = {
                    "delay_h": params["delay_h"],
                    "dt_min": res["dt_min"],
                    "r": res["r"],
                    "dose_f_mbq_per_kg": params["dose_f_mbq_per_kg"],
                    "g": params["g"],
                    "shift_mm": params["shift_mm"],
                    "noise_enabled": params["noise_enabled"],
                    **row,
                }
                writer.writerow(out)
