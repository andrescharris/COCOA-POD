# Andres Charris Molina
import os
import sys
import subprocess
import pandas as pd
import numpy as np
import pyqtgraph as pg
pg.setConfigOption('background', 'w')  # white background
pg.setConfigOption('foreground', 'k')  # black axes/labels
import matplotlib.pyplot as plt
import contourpy   # contour engine of matplotlib (fast, no figure needed)
from scipy.ndimage import maximum_filter
from scipy.signal import find_peaks

from PyQt6.QtWidgets import (
	QApplication, QMainWindow, QWidget,
	QVBoxLayout, QHBoxLayout, QPushButton,
	QLabel, QFileDialog, QMessageBox, QLineEdit,
	QComboBox, QGroupBox, QGraphicsRectItem, QCheckBox, QInputDialog, QButtonGroup,
	QScrollArea, QFrame, QSizePolicy, QDialog, QFormLayout, QDoubleSpinBox,
	QDialogButtonBox
)
from PyQt6.QtGui import (QPixmap, QPainter, QDesktopServices, QImage, QRegion,
						 QPdfWriter, QPageSize)
from PyQt6.QtCore import Qt, QRectF, QUrl, QPoint, QSizeF, QMarginsF


# jet_mod.mat (MATLAB colormap used for the STOCSY correlation, 128 colours):
# dark blue -> blue -> cyan -> yellow -> red -> dark red.
# Rebuilt exactly (error < 1e-7) from its 6 anchor rows.
_ANCH = [0, 15, 45, 64, 103, 127]
_ANCH_RGB = np.array([[0, 0, 0.53125], [0, 0, 1], [0, 1, 1],
					  [1, 1, 0], [1, 0, 0], [0.5, 0, 0]])
COCOA_CMAP = np.stack([np.interp(np.arange(128), _ANCH, _ANCH_RGB[:, k]) for k in range(3)], axis=1)

MEAN_GRAY = (128, 128, 128)   # mean JRES contours, [0.5 0.5 0.5] as in MATLAB
# Public 1H peak-search pages (same as the MATLAB GUI). The peaks are copied to the
# clipboard, so on the page you only paste them (Ctrl+V).
PUBLIC_DATABASES = {
	"HMDB": "https://hmdb.ca/spectra/nmr_one_d_search/new",
	"GISSMO": "https://gissmo.bmrb.io/peak_search",
	"COLMAR": "https://spin.ccic.osu.edu/index.php/query1d",
	"BMRB": "https://bmrb.io/search/multiple_peak_search.php",
}

# NMRMultiDB app, opened from the Database panel (same folder as this file)
NMRMULTIDB_FILE = "NMRMultiDB_Cl.py"

BOX_WIDTH = 1                 # line width of the frame (box on) around the 1D and 2D plots

# -------- Tilt + symmetrize (optional, same functions and values as MAPA) --------
# Default: non-tilted JRES (ntJRES). With 'Tilt + symmetrize' the STOCSY 2D is done on the
# tilted and symmetrized JRES: the input for CSMDB.
RESOLUTION_TOLERANCE = 0.0004    # F1 and F2 resolutions differ (ppm): ask to interpolate
# jresSymmetrize.m, odd number of F1 points: the centre row (J = 0) is replaced by the row
# just before it, s(n1half, :). False = same as MATLAB.
FIX_SYMMETRIZE_CENTER = False
INTERPOLATION_QUESTION = (
	'The resolution of F1 and F2 are different; the data must be interpolated to tilt them. '
	'If you agree, press "Yes"; otherwise, press "No," and the data will be tilted without '
	'interpolation. It is recommended to review the 2D spectrum with interpolation ("Yes") '
	'and without interpolation ("No") to evaluate the quality of the traces')


def bilinear(arr, x_axis, y_axis, x, y):
	"""Bilinear interpolation of arr[y, x] at points (x, y), like MATLAB interp2.
	Axes must be evenly spaced (they can be decreasing)."""
	fx = (x - x_axis[0]) / (x_axis[1] - x_axis[0])
	fy = (y - y_axis[0]) / (y_axis[1] - y_axis[0])
	fx = np.clip(fx, 0, len(x_axis) - 1.000001)
	fy = np.clip(fy, 0, len(y_axis) - 1.000001)
	x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
	wx, wy = fx - x0, fy - y0
	return ((1 - wy) * ((1 - wx) * arr[y0, x0] + wx * arr[y0, x0 + 1]) +
			wy * ((1 - wx) * arr[y0 + 1, x0] + wx * arr[y0 + 1, x0 + 1]))


#------------------------Tilt + symmetrize (from MAPA, same as the MATLAB .m)-----------------------
def matlab_round(x):
	"""MATLAB round: halves away from zero (numpy rounds halves to even)."""
	x = np.asarray(x, dtype=float)
	return np.sign(x) * np.floor(np.abs(x) + 0.5)


def needs_interpolation(f1, f2):
	"""True if the F1 and F2 resolutions (ppm) differ more than the tolerance."""
	res_f1, res_f2 = abs(f1[0] - f1[1]), abs(f2[0] - f2[1])
	return abs(res_f1 - res_f2) > RESOLUTION_TOLERANCE


def jres_tilt(f2, f1, spint):
	"""jres_tilt.m: each F1 row shifted (circshift) by round((f1 - f1(1)) / df2) points,
	corrected so that the centre row is not moved. F1 and F2 in ppm. 2D or 3D (F1 x F2 x ...)."""
	df2 = f2[1] - f2[0]
	nshift = matlab_round((np.asarray(f1) - f1[0]) / df2).astype(int)
	nshift -= nshift[int(matlab_round(len(f1) / 2)) - 1]        # nshift(round(length(f1)/2))
	tilt = np.empty_like(spint)
	for row, shift in enumerate(nshift):
		tilt[row] = np.roll(spint[row], shift, axis=0)
	return tilt


def jres_tilt_interp(f2, f1, spint):
	"""interp2(f2mat, f1mat, spint, f2mat - f1mat, f1mat): each F1 row read at f2 - f1,
	linear interpolation, NaN outside the spectrum (as interp2). 2D or 3D."""
	f2 = np.asarray(f2, dtype=float)
	order = np.argsort(f2)                       # np.interp needs an increasing axis
	f2_sorted = f2[order]
	tilt = np.empty(spint.shape, dtype=np.float32)
	for row, f1_value in enumerate(f1):
		values = spint[row][order]
		query = f2 - f1_value
		if values.ndim == 1:
			tilt[row] = np.interp(query, f2_sorted, values, left=np.nan, right=np.nan)
		else:
			for s in range(values.shape[1]):
				tilt[row, :, s] = np.interp(query, f2_sorted, values[:, s],
											left=np.nan, right=np.nan)
	return tilt


def jres_symmetrize(s, fix_center=FIX_SYMMETRIZE_CENTER):
	"""jresSymmetrize.m: each point = min(point, mirror point across the centre of F1).
	NaN are ignored as MATLAB min (np.fmin). 2D or 3D (F1 x F2 x ...)."""
	n1 = s.shape[0]
	n1half = n1 // 2
	if n1 % 2 == 1:
		top = s[:n1half]                                   # s(1:n1half, :)        J < 0
		bottom = s[n1half + 1:n1][::-1]                    # flipud(s(n1half+2:n1, :))  J > 0
		half = np.fmin(top, bottom)
		center = s[n1half] if fix_center else s[n1half - 1]  # MATLAB: s(n1half, :)
		return np.concatenate([half, center[None], half[::-1]], axis=0)
	top = s[:n1half]
	bottom = s[n1half:][::-1]
	half = np.fmin(top, bottom)
	return np.concatenate([half, half[::-1]], axis=0)


class SaveFigureDialog(QDialog):
	"""Options for Save fig.: what to save, width and resolution (dpi).
	The height follows the proportions on the screen: resize the window first to change them."""

	TARGETS = ["Plots: 1D + 2D", "2D plot", "1D plot", "Whole window"]

	def __init__(self, parent, size_of):
		super().__init__(parent)
		self.setWindowTitle("Save figure")
		self.size_of = size_of            # function: target name -> (width, height) on screen
		form = QFormLayout(self)

		self.target = QComboBox()
		self.target.addItems(self.TARGETS)
		form.addRow("Save:", self.target)

		self.width_cm = QDoubleSpinBox()
		self.width_cm.setRange(2, 100)
		self.width_cm.setDecimals(1)
		self.width_cm.setSingleStep(0.5)
		self.width_cm.setValue(17.0)
		self.width_cm.setSuffix(" cm")
		self.width_cm.setToolTip("17 cm = full page width (double column)\n8.5 cm = one column")
		form.addRow("Width:", self.width_cm)

		self.dpi = QComboBox()
		self.dpi.setEditable(True)
		self.dpi.addItems(["150", "300", "600", "1200"])
		self.dpi.setCurrentText("300")
		form.addRow("Resolution (dpi):", self.dpi)

		self.info = QLabel()
		self.info.setStyleSheet("color: gray;")
		form.addRow("", self.info)
		note = QLabel("Height keeps the proportions on the screen.\n"
					  "Format from the file name: .png, .tif, .jpg or .pdf (vector).")
		note.setStyleSheet("color: gray; font-size: 9pt;")
		form.addRow(note)

		buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
								   QDialogButtonBox.StandardButton.Cancel)
		buttons.accepted.connect(self.accept)
		buttons.rejected.connect(self.reject)
		form.addRow(buttons)

		for signal in (self.target.currentIndexChanged, self.width_cm.valueChanged,
					   self.dpi.currentTextChanged):
			signal.connect(self.update_info)
		self.update_info()

	def get_dpi(self):
		try:
			return max(50, min(2400, int(float(self.dpi.currentText()))))
		except ValueError:
			return 300

	def update_info(self, *args):
		w, h = self.size_of(self.target.currentText())
		width_cm = self.width_cm.value()
		height_cm = width_cm * h / w if w else 0
		dpi = self.get_dpi()
		px_w, px_h = round(width_cm / 2.54 * dpi), round(height_cm / 2.54 * dpi)
		self.info.setText(f"{width_cm:.1f} x {height_cm:.1f} cm  ->  {px_w} x {px_h} pixels at {dpi} dpi")


class MainWindow(QMainWindow):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("COCOA-POD  (Python, version 2026-12-01)")  # Title
		self.resize(1200, 650)

		central = QWidget()
		self.setCentralWidget(central)

		main_layout = QVBoxLayout()
		central.setLayout(main_layout)

		#-------------Title----------------
		title = QLabel("COrrelation COmparison Analysis for Peak Overlap Detection (COCOA-POD)")
		title.setAlignment(Qt.AlignmentFlag.AlignCenter)
		title.setStyleSheet("font-size:18px; font-weight:bold;")
		main_layout.addWidget(title)

		#--------------------Plot area----------------
		# 1D panel on top: sum projection of the JRES / p-STOCSY (like B in MATLAB)
		self.view1d = pg.PlotWidget()
		main_layout.addWidget(self.view1d, stretch=1)
		self.view1d.hideAxis('bottom')
		self.view1d.hideAxis('left')
		self.view1d.hideAxis('top')
		self.view1d.hideAxis('right')
		self.view1d.getViewBox().invertX(True)

		self.view = pg.PlotWidget()  # Area to plot JRES (2D, below)
		main_layout.addWidget(self.view, stretch=3)  # 2D plot takes most of the space
		self.view1d.setXLink(self.view)               # same ppm zoom in 1D and 2D
		for v in (self.view1d, self.view):            # same left margin -> ppm axes aligned
			v.getAxis('left').setWidth(60)
			for side in ('left', 'bottom', 'top', 'right'):     # closed frame, like MATLAB 'box on'
				v.getAxis(side).setPen(pg.mkPen('k', width=BOX_WIDTH))
				v.getAxis(side).setTextPen('k')
			for side in ('top', 'right'):                       # top / right: only the line
				v.getAxis(side).setStyle(showValues=False, tickLength=0)
		self.view.getViewBox().wheelEvent = self.wheelEvent  # Mouse wheel controls contour levels
		# Mouse drag: our own handler for horizontal / vertical zoom
		self.zoom_axis = None      # None = normal, 'x' = horizontal zoom, 'y' = vertical zoom
		self.sel_rect = None       # selection rectangle while dragging
		self._orig_drag = self.view.getViewBox().mouseDragEvent
		self.view.getViewBox().mouseDragEvent = self.mouse_drag

		# J-coupling measurement with the mouse
		self.measure_active = False
		self.first_point = None    # first clicked peak (F2, F1)
		self.measure_items = []    # markers, lines and labels on the plot
		self.view.scene().sigMouseClicked.connect(self.measure_click)
		self.view.getViewBox().setMouseEnabled(x=True, y=True)
		self.view.getViewBox().setMouseMode(pg.ViewBox.PanMode)
		self.view.getViewBox().setAspectLocked(False)
		self.view.hideAxis('bottom')  # Axes are shown after loading data
		self.view.hideAxis('left')
		self.view.hideAxis('top')
		self.view.hideAxis('right')

		# ----------------------Control area----------------
		# The panels go inside a scroll area: on small screens the window can be made
		# narrower and a horizontal scroll bar appears under the panels
		control_layout = QHBoxLayout()
		control_layout.setContentsMargins(0, 0, 0, 0)
		controls = QWidget()
		controls.setLayout(control_layout)
		self.controls_scroll = QScrollArea()
		self.controls_scroll.setWidget(controls)
		self.controls_scroll.setWidgetResizable(True)
		self.controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
		self.controls_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
		main_layout.addWidget(self.controls_scroll)

		group_style = """QGroupBox {font-weight: bold;font-size:11pt}"""

		# Frame 1: Import data
		frame1 = QGroupBox("Import data")
		frame1.setStyleSheet(group_style)
		layout1 = QVBoxLayout()
		frame1.setLayout(layout1)
		frame1.setMinimumHeight(60)

		row_1_1 = QHBoxLayout()
		row_1_2 = QHBoxLayout()
		layout1.addLayout(row_1_1)
		layout1.addLayout(row_1_2)

		# Step 1: spectrometer frequency in MHz (F1 ppm -> Hz)
		self.freq_c = QLineEdit()
		self.freq_c.setPlaceholderText("1. MHz")
		self.freq_c.setMaximumWidth(70)
		self.freq_c.setToolTip("Step 1: spectrometer frequency in MHz, e.g. 600.13.\n"
							   "F1 (Hz) = F1 (ppm) x frequency (MHz).\n"
							   "After loading, change it and press Enter to update the plot.")
		self.freq_c.returnPressed.connect(self.replot_if_loaded)
		row_1_1.addWidget(self.freq_c)

		# Step 2: file type
		self.combo = QComboBox()
		self.combo.setPlaceholderText("2. File type")
		self.combo.addItems([".csv (one file per spectrum)", ".mat (MATLAB: 3D array, f1, f2)"])
		self.combo.setToolTip("Step 2: .csv = several MestReNova exports (one per sample)\n"
							  ".mat = one MATLAB file with the 3D array, f1 and f2")
		self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
		self.combo.setMinimumContentsLength(5)   # narrow box; the list still shows the full text
		row_1_1.addWidget(self.combo)

		# Step 3: load
		self.load_data = QPushButton("3. Load data")
		self.load_data.clicked.connect(self.load_jres)
		row_1_2.addWidget(self.load_data)

		# Optional: tilt + symmetrize (as MAPA). Default: non-tilted JRES (ntJRES)
		self.tilt_check = QCheckBox("Tilt + sym.")
		self.tilt_check.setToolTip(
			"Unchecked (default): STOCSY 2D on the non-tilted JRES (ntJRES), as COCOA-POD.\n"
			"Checked: at Load data the JRES are tilted and symmetrized (as MAPA:\n"
			"jres_tilt, jresSymmetrize; F2 is not changed). If the F1 and F2\n"
			"resolutions differ, you are asked whether to interpolate.\n"
			"Use it to make the tilted STOCSY 2D for CSMDB (NMRMultiDB).\n"
			"Changing it needs Load data again.")
		self.tilt_check.toggled.connect(self.tilt_mode_changed)
		row_1_2.addWidget(self.tilt_check)

		# Frame 2: STOCSY
		frame2 = QGroupBox("STOCSY")
		frame2.setStyleSheet(group_style)
		layout2 = QVBoxLayout()
		frame2.setLayout(layout2)
		frame2.setMinimumHeight(60)

		row_2_1 = QHBoxLayout()
		row_2_2 = QHBoxLayout()
		layout2.addLayout(row_2_1)
		layout2.addLayout(row_2_2)

		self.peak_threshold = QLineEdit()
		self.peak_threshold.setPlaceholderText("Peak thr (%)")
		self.peak_threshold.setMinimumWidth(80)
		self.peak_threshold.setToolTip("Peak picking on the JRES sum spectrum.\n"
									   "Threshold in % of the highest peak (e.g. 5).\n"
									   "Press Enter to run.")
		self.peak_threshold.returnPressed.connect(self.peak_picking)
		row_2_1.addWidget(self.peak_threshold)

		self.analysis_c = QPushButton("Analysis")
		self.analysis_c.setToolTip("Compute the 2D STOCSY (covariance and correlation) for the driver peak")
		self.analysis_c.clicked.connect(self.run_analysis)
		row_2_1.addWidget(self.analysis_c)

		self.corr_threshold = QLineEdit()
		self.corr_threshold.setPlaceholderText("Corr (0-1)")
		self.corr_threshold.setMinimumWidth(65)
		self.corr_threshold.setToolTip("Correlation filter for the STOCSY 2D:\n"
									   "regions with correlation below this value are removed.\n"
									   "Empty = no filter. Press Enter to apply.")
		self.corr_threshold.returnPressed.connect(self.corr_threshold_changed)
		row_2_1.addWidget(self.corr_threshold)

		# Number of contours of the STOCSY (ncont in nmrContourPlot.m)
		self.ncont_c = QLineEdit()
		self.ncont_c.setPlaceholderText("Contours")
		self.ncont_c.setMinimumWidth(60)
		self.ncont_c.setToolTip("Number of STOCSY contour levels (ncont). Press Enter to redraw.")
		self.ncont_c.returnPressed.connect(self.corr_threshold_changed)
		row_2_1.addWidget(self.ncont_c)

		self.driver_peak = QComboBox()
		self.driver_peak.addItem("Driver peak")  # Title item (selecting it shows the JRES again)
		self.driver_peak.setToolTip("Choose a picked peak as STOCSY driver")
		self.driver_peak.setMinimumContentsLength(20)   # show the full 'ppm | Hz' text
		self.driver_peak.activated.connect(self.select_driver)
		row_2_2.addWidget(self.driver_peak)

		self.plot_stocsy = QPushButton("Plot")
		self.plot_stocsy.clicked.connect(self.plot_stocsy_clicked)
		row_2_2.addWidget(self.plot_stocsy)

		self.save_fig = QPushButton("Save fig.")
		self.save_fig.clicked.connect(self.savefigure)
		row_2_2.addWidget(self.save_fig)

		# Row 3: which contours are shown (the Wheel choice is in row 1, next to Contours)
		row_2_3 = QHBoxLayout()
		layout2.addLayout(row_2_3)
		lbl_show = QLabel("Show:")
		lbl_show.setStyleSheet("font-weight:bold;")
		row_2_3.addWidget(lbl_show)
		self.show_mean_check = QCheckBox("Mean JRES")
		self.show_mean_check.setChecked(True)
		self.show_mean_check.setToolTip("Show / hide the grey contours of the mean JRES")
		self.show_stocsy_check = QCheckBox("STOCSY")
		self.show_stocsy_check.setChecked(True)
		self.show_stocsy_check.setToolTip("Show / hide the coloured STOCSY contours")
		for c in (self.show_mean_check, self.show_stocsy_check):
			c.stateChanged.connect(self.update_contours)
			row_2_3.addWidget(c)
		self.show_peaks_check = QCheckBox("Peaks")
		self.show_peaks_check.setChecked(True)
		self.show_peaks_check.setToolTip("Show / hide the picked peaks (red dots).\n"
										 "Hidden automatically when the STOCSY is drawn.")
		self.show_peaks_check.stateChanged.connect(self.update_peaks_visibility)
		row_2_3.addWidget(self.show_peaks_check)
		self.show_1d_jres_check = QCheckBox("1D JRES")
		self.show_1d_jres_check.setChecked(True)
		self.show_1d_jres_check.setToolTip("Show / hide the 1D JRES projection (top panel)")
		self.show_1d_stocsy_check = QCheckBox("1D STOCSY")
		self.show_1d_stocsy_check.setChecked(True)
		self.show_1d_stocsy_check.setToolTip("Show / hide the 1D STOCSY trace (top panel),\n"
											 "with its driver and picked peaks")
		for c in (self.show_1d_jres_check, self.show_1d_stocsy_check):
			c.stateChanged.connect(self.update_1d_visibility)
			row_2_3.addWidget(c)
		lbl_wheel = QLabel("Wheel:")
		lbl_wheel.setStyleSheet("font-weight:bold;")
		row_2_1.addSpacing(6)
		row_2_1.addWidget(lbl_wheel)            # next to the Contours box
		self.wheel_stocsy_check = QCheckBox("STOCSY")
		self.wheel_stocsy_check.setChecked(True)
		self.wheel_stocsy_check.setToolTip("Mouse wheel changes the STOCSY contour levels")
		self.wheel_mean_check = QCheckBox("Mean")
		self.wheel_mean_check.setToolTip("Mouse wheel changes the mean JRES contour levels")
		# Only one at a time: the wheel never redraws both sets together
		self.wheel_group = QButtonGroup(self)
		self.wheel_group.setExclusive(True)
		for c in (self.wheel_stocsy_check, self.wheel_mean_check):
			self.wheel_group.addButton(c)
			row_2_1.addWidget(c)
		row_2_3.addStretch(1)

		# Frame 3: Database
		frame3 = QGroupBox("Database")
		frame3.setStyleSheet(group_style)
		layout3 = QVBoxLayout()
		frame3.setLayout(layout3)
		frame3.setMinimumHeight(60)

		row_3_1 = QHBoxLayout()
		row_3_2 = QHBoxLayout()
		layout3.addLayout(row_3_1)
		layout3.addLayout(row_3_2)

		self.peak_picing = QPushButton("Peak picking")
		self.peak_picing.setToolTip("Peak picking on the 1D STOCSY (top panel):\n"
									"peaks above 'Cov. Threshold' (% of the 1D maximum)\n"
									"with correlation above 'Corr. Threshold' (0-1).\n"
									"Picked peaks: green circles.")
		self.peak_picing.clicked.connect(self.peak_picking_1d)
		row_3_1.addWidget(self.peak_picing)

		self.covpeak_threshold = QLineEdit()
		self.covpeak_threshold.setPlaceholderText("Cov. thr (%)")
		self.covpeak_threshold.setMinimumWidth(70)
		self.covpeak_threshold.setToolTip("Minimum height of a 1D STOCSY peak, in % of the 1D maximum (0-100).\n"
										  "Empty = 5 %. Press Enter to pick the peaks.")
		self.covpeak_threshold.returnPressed.connect(self.peak_picking_1d)
		row_3_1.addWidget(self.covpeak_threshold)

		self.corrpeak_threshold = QLineEdit()
		self.corrpeak_threshold.setPlaceholderText("Corr. thr (0-1)")
		self.corrpeak_threshold.setMinimumWidth(80)
		self.corrpeak_threshold.setToolTip("Minimum correlation of a 1D STOCSY peak (0-1).\n"
										   "Empty = 0.5. Press Enter to pick the peaks.")
		self.corrpeak_threshold.returnPressed.connect(self.peak_picking_1d)
		row_3_1.addWidget(self.corrpeak_threshold)

		# Order follows the work: save the traces -> NMRMultiDB -> public databases
		self.btn_save_1d = QPushButton("Save 1D")
		self.btn_save_1d.setToolTip("Save the 1D STOCSY trace (top panel) as .csv:\n"
									"columns f2 (ppm), Correlation, Covariance,\n"
									"the same format as the STOCSY 1D app, to load it in NMRMultiDB.")
		self.btn_save_1d.clicked.connect(self.save_1d_stocsy)
		row_3_2.addWidget(self.btn_save_1d)

		self.btn_save_2d = QPushButton("Save 2D")
		self.btn_save_2d.setToolTip("Save the 2D STOCSY (covariance and correlation, F1 x F2)\n"
									"as a MATLAB .mat file, e.g. to plot it with nmrContourPlot.")
		self.btn_save_2d.clicked.connect(self.save_2d_stocsy)
		row_3_2.addWidget(self.btn_save_2d)

		self.btn_nmrmultidb = QPushButton("NMRMultiDB")
		self.btn_nmrmultidb.setToolTip(f"Open the NMRMultiDB database app ({NMRMULTIDB_FILE})")
		self.btn_nmrmultidb.clicked.connect(self.open_nmrmultidb)
		row_3_2.addWidget(self.btn_nmrmultidb)

		self.db_c = QComboBox()
		self.db_c.setPlaceholderText("Public database")
		self.db_c.addItems(list(PUBLIC_DATABASES))
		self.db_c.setToolTip("Copies the picked 1D STOCSY peaks (ppm, one per line) and\n"
							 "opens the peak search page: just paste them (Ctrl+V).")
		self.db_c.activated.connect(self.open_public_database)
		self.db_c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
		self.db_c.setMinimumContentsLength(8)   # narrow box; the list still shows the full names
		row_3_2.addWidget(self.db_c)

		# Frame 4: View / zoom controls
		frame4 = QGroupBox("View")
		frame4.setStyleSheet(group_style)
		layout4 = QVBoxLayout()
		frame4.setLayout(layout4)
		frame4.setMinimumHeight(60)

		row_4_1 = QHBoxLayout()
		row_4_2 = QHBoxLayout()
		layout4.addLayout(row_4_1)
		layout4.addLayout(row_4_2)

		self.btn_pan = QPushButton("Pan")
		self.btn_zoom = QPushButton("Box zoom")
		self.btn_hzoom = QPushButton("H zoom")
		self.btn_vzoom = QPushButton("V zoom")
		self.btn_reset = QPushButton("Reset")
		self.btn_zoom.setToolTip("Drag a rectangle to zoom both axes")
		self.btn_hzoom.setToolTip("Drag left-right to zoom only the ppm axis")
		self.btn_vzoom.setToolTip("Drag up-down to zoom only the Hz axis")
		for b in (self.btn_pan, self.btn_zoom, self.btn_hzoom, self.btn_vzoom):
			b.setCheckable(True)
		self.btn_pan.setChecked(True)
		self.btn_pan.clicked.connect(self.set_pan_mode)
		self.btn_zoom.clicked.connect(lambda: self.set_zoom_mode(None))
		self.btn_hzoom.clicked.connect(lambda: self.set_zoom_mode('x'))
		self.btn_vzoom.clicked.connect(lambda: self.set_zoom_mode('y'))
		self.btn_reset.clicked.connect(self.reset_view)
		for b in (self.btn_pan, self.btn_zoom, self.btn_hzoom, self.btn_vzoom, self.btn_reset):
			row_4_1.addWidget(b)

		# (label, x factor, y factor, tooltip): < 1 zooms in, > 1 zooms out
		zoom_buttons = [
			("X +", 0.8, 1, "Zoom in horizontally (ppm)"),
			("X −", 1.25, 1, "Zoom out horizontally (ppm)"),
			("Y +", 1, 0.8, "Zoom in vertically (Hz)"),
			("Y −", 1, 1.25, "Zoom out vertically (Hz)"),
		]
		for label, sx, sy, tip in zoom_buttons:
			b = QPushButton(label)
			b.setToolTip(tip)
			b.clicked.connect(lambda _, sx=sx, sy=sy: self.zoom_step(sx, sy))
			row_4_2.addWidget(b)

		# J-coupling measurement (View panel, third row)
		row_4_3 = QHBoxLayout()          # placed in the View panel, next to the 1D zoom

		self.btn_measure = QPushButton("Measure J")
		self.btn_measure.setCheckable(True)
		self.btn_measure.setToolTip("Click a peak, then a second peak:\n"
									"shows the distance in F1 (J, Hz) and F2 (ppm, Hz).\n"
									"Esc cancels the first point.")
		self.btn_measure.clicked.connect(self.toggle_measure)
		row_4_3.addWidget(self.btn_measure)

		self.snap_check = QCheckBox("Snap to peak")
		self.snap_check.setChecked(True)
		self.snap_check.setToolTip("Move each click to the highest point nearby")
		row_4_3.addWidget(self.snap_check)

		self.btn_clear_meas = QPushButton("Clear J")
		self.btn_clear_meas.clicked.connect(self.clear_measurements)
		row_4_3.addWidget(self.btn_clear_meas)

		# Row 3 of View: zoom of the 1D projection (X is linked with the 2D)
		row_4_4 = QHBoxLayout()
		layout4.addLayout(row_4_4)
		lbl_1d = QLabel("1D:")
		lbl_1d.setStyleSheet("font-weight:bold;")
		row_4_4.addWidget(lbl_1d)
		zoom_1d_buttons = [
			("Y +", 1, 0.8, "1D: zoom in intensity (baseline fixed)"),
			("Y −", 1, 1.25, "1D: zoom out intensity"),
		]
		for label, sx, sy, tip in zoom_1d_buttons:
			b = QPushButton(label)
			b.setToolTip(tip)
			b.clicked.connect(lambda _, sx=sx, sy=sy: self.zoom_1d(sx, sy))
			row_4_4.addWidget(b)
		row_4_4.addSpacing(12)
		row_4_4.addLayout(row_4_3)        # Measure J, Snap to peak, Clear J
		row_4_4.addStretch(1)

		self.statusBar().showMessage("Step 1: enter the spectrometer frequency (MHz)  →  "
									 "Step 2: choose the file type  →  Step 3: Load data")

		# Control layout
		control_layout.addWidget(frame1, 1)   # Import data: smaller
		control_layout.addWidget(frame2, 3)
		control_layout.addWidget(frame3, 2)
		control_layout.addWidget(frame4, 3)
		self.stocsy_shown = False
		self.colorbars()                 # reserve the colour-bar space from the start

		# Buttons may shrink to their text (Qt keeps them >= 80 px wide by default),
		# so the panels fit on smaller screens without changing how the buttons look
		for b in controls.findChildren(QPushButton):
			b.setSizePolicy(QSizePolicy.Policy.Preferred, b.sizePolicy().verticalPolicy())
			b.setMinimumWidth(b.fontMetrics().horizontalAdvance(b.text()) + 16)

		# Scroll area: as tall as the panels (+ room for the horizontal scroll bar)
		bar = self.controls_scroll.horizontalScrollBar().sizeHint().height()
		self.controls_scroll.setFixedHeight(controls.sizeHint().height() + bar)

		# Open the window at a size that fits the screen (laptops included)
		screen = QApplication.primaryScreen().availableGeometry()
		self.resize(min(1500, int(screen.width() * 0.95)), min(850, int(screen.height() * 0.9)))

	#------------------------Load JRES-----------------------
	# Load JRES spectra from a set. The set is built and processed in MestReNova
	def load_jres(self):
		# Step 1: spectrometer frequency (asked if the box is empty or wrong)
		freq = self.get_freq()
		if freq is None:
			freq, ok = QInputDialog.getDouble(
				self, "Step 1: Spectrometer frequency",
				"NMR spectrometer frequency (MHz):\n(F1 Hz = F1 ppm x MHz)",
				600.0, 1.0, 2000.0, 4)
			if not ok:
				return
			self.freq_c.setText(f"{freq:g}")
		self.spec_freq = freq

		# Step 2: file type (asked if not selected)
		if self.combo.currentIndex() < 0:
			items = [self.combo.itemText(i) for i in range(self.combo.count())]
			choice, ok = QInputDialog.getItem(
				self, "Step 2: File type", "Select the type of file:", items, 0, False)
			if not ok:
				return
			self.combo.setCurrentText(choice)

		# Step 3: read the data
		if self.combo.currentIndex() == 0:
			result = self.read_csv_set()
		else:
			result = self.read_mat_file()
		if result is None:
			return
		f1, f2, JRES = result

		# Empty cells (e.g. a tab at the end of each CSV line) become NaN and would
		# make the whole STOCSY NaN: replace them by 0
		n_nan = int(np.isnan(JRES).sum())
		if n_nan:
			np.nan_to_num(JRES, copy=False)
			note = f"{n_nan} empty values set to 0"
			self.load_info = f"{self.load_info}  |  {note}" if self.load_info else note

		# Optional: tilt + symmetrize (as MAPA), the input for CSMDB
		self.jres_mode = {"tilted": False, "interpolated": False}
		if self.tilt_check.isChecked():
			result = self.tilt_symmetrize(f1, f2, JRES)
			if result is None:
				return
			f2, JRES = result
		self.f1_raw, self.f2_axis, self.JRES = f1, f2, JRES

		self.mean_jres = np.nan_to_num(self.JRES.mean(axis=2))
		self.mean_jres[self.mean_jres < 0] = 0
		self.sum_jres = np.nan_to_num(self.JRES.sum(axis=2))   # used for peak picking
		self.sum_jres[self.sum_jres < 0] = 0
		self.peaks = None          # old peaks belong to the old data
		self.driver_peak.clear()
		self.driver_peak.addItem("Driver peak")
		self.stocsy_row = None

		self.compute_f1_axis()
		self.compute_mean_contours()
		self.plot_jres_contour()
		nf1, nf2, n = self.JRES.shape
		self.statusBar().showMessage(
			f"Loaded {n} spectra  |  {self.mode_text()}  |  F1: {nf1} points ({self.f1_axis.min():.1f} to "
			f"{self.f1_axis.max():.1f} Hz)  |  F2: {nf2} points  |  {self.spec_freq:g} MHz"
			+ (f"  |  {self.load_info}" if self.load_info else ""))

	#------------------------Readers-----------------------
	def read_csv_set(self):
		"""Several MestReNova .csv files: row 0 = F2 (ppm), column 0 = F1."""
		files, _ = QFileDialog.getOpenFileNames(
			self, "Select JRES spectra", "", "CSV Files (*.csv)")
		if not files:
			return None

		first_sp = self.read_one_csv(files[0])
		f2 = first_sp[0, 1:].astype(np.float32)
		f1 = first_sp[1:, 0].astype(np.float32)
		nf1, nf2, n = len(f1), len(f2), len(files)

		JRES = np.zeros((nf1, nf2, n), dtype=np.float32)   # F1 x F2 x samples
		for K, spectrum in enumerate(files):
			data = self.read_one_csv(spectrum)
			if data[1:, 1:].shape != (nf1, nf2):
				QMessageBox.warning(self, "Error", f"Wrong size in:\n{spectrum}")
				return None
			JRES[:, :, K] = data[1:, 1:]

		self.files = files
		self.load_info = ""
		return f1, f2, JRES

	@staticmethod
	def read_one_csv(path):
		"""Read one exported spectrum and drop completely empty rows/columns
		(a tab at the end of each line creates an empty column)."""
		df = pd.read_csv(path, delimiter="\t", header=None)
		df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
		return df.to_numpy(dtype=np.float64)

	def read_mat_file(self):
		"""One MATLAB .mat file with a 3D array and the vectors f1 and f2."""
		path, _ = QFileDialog.getOpenFileName(
			self, "Select MATLAB file", "", "MATLAB files (*.mat)")
		if not path:
			return None

		# Read all variables (old .mat with scipy, v7.3 .mat with h5py)
		try:
			from scipy.io import loadmat
			raw = loadmat(path)
			variables = {k: np.asarray(v) for k, v in raw.items() if not k.startswith("__")}
		except Exception as e_scipy:
			try:
				import h5py
			except ImportError:
				QMessageBox.critical(self, "Error", "Could not read the .mat file.\n"
									 "If it is MATLAB v7.3, install h5py:  pip install h5py\n\n"
									 f"{e_scipy}")
				return None
			if not h5py.is_hdf5(path):
				QMessageBox.critical(self, "Error", f"Could not read the .mat file:\n{e_scipy}")
				return None
			with h5py.File(path, "r") as h:
				# h5py gives MATLAB arrays with reversed dimensions: .T restores them
				variables = {k: np.array(h[k]).T for k in h.keys()
							 if isinstance(h[k], h5py.Dataset)}

		numeric = {k: v for k, v in variables.items()
				   if np.issubdtype(v.dtype, np.number) and v.size > 1}
		cubes = {k: v for k, v in numeric.items() if v.ndim == 3}
		vectors = {k: v.ravel() for k, v in numeric.items()
				   if v.ndim <= 2 and min(v.shape) == 1}
		found = ", ".join(f"{k} {v.shape}" for k, v in numeric.items())

		if not cubes:
			QMessageBox.critical(self, "Error", f"No 3D array found in the file.\nVariables: {found}")
			return None
		cube_name = max(cubes, key=lambda k: cubes[k].size)   # the biggest 3D array
		cube = np.real(cubes[cube_name])

		# f1 and f2: by name first (f1, F1, f1_ppm...), otherwise by length
		def by_name(tag):
			for k in vectors:
				if tag in k.lower():
					return k
			return None
		f1_name, f2_name = by_name("f1"), by_name("f2")
		if f1_name is None or f2_name is None:
			matching = [k for k in vectors if len(vectors[k]) in cube.shape]
			if len(matching) < 2:
				QMessageBox.critical(self, "Error",
									 "Could not find the f1 and f2 vectors.\n"
									 f"Name them f1 and f2 in MATLAB.\nVariables: {found}")
				return None
			matching.sort(key=lambda k: len(vectors[k]))
			f1_name, f2_name = matching[0], matching[-1]   # F2 (ppm) is the longer axis

		f1 = np.real(vectors[f1_name]).astype(np.float32)
		f2 = np.real(vectors[f2_name]).astype(np.float32)

		# Put the cube in the order F1 x F2 x samples, whatever order it had in MATLAB
		dims = list(range(3))
		try:
			ax_f1 = next(d for d in dims if cube.shape[d] == len(f1))
			ax_f2 = next(d for d in dims if cube.shape[d] == len(f2) and d != ax_f1)
		except StopIteration:
			QMessageBox.critical(self, "Error",
								 f"Sizes do not match:\n{cube_name} {cube.shape}, "
								 f"{f1_name} ({len(f1)}), {f2_name} ({len(f2)})")
			return None
		ax_n = next(d for d in dims if d not in (ax_f1, ax_f2))
		JRES = np.transpose(cube, (ax_f1, ax_f2, ax_n)).astype(np.float32)

		self.files = [path]
		self.load_info = f"MATLAB: {cube_name}{cube.shape}, f1 = {f1_name}, f2 = {f2_name}"
		return f1, f2, JRES

	#------------------------Tilt + symmetrize (optional)-----------------------
	def tilt_symmetrize(self, f1, f2, JRES):
		"""As MAPA (prepare_dataset): tilt (with or without interpolation, asked if the F1
		and F2 resolutions differ) and symmetrize. No zeros are added to F2 here (MAPA adds
		them for its traces): F2 stays the same as the loaded data.
		F1 must be in ppm for the tilt: if it was given in Hz it is divided by the MHz."""
		f1_ppm = np.asarray(f1, dtype=float)
		if np.abs(f1_ppm).max() >= 1.0:              # F1 in Hz -> ppm
			f1_ppm = f1_ppm / self.spec_freq
		interpolate = False
		if needs_interpolation(f1_ppm, f2):
			answer = QMessageBox.question(
				self, "Interpolation", INTERPOLATION_QUESTION,
				QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
				QMessageBox.StandardButton.Yes)
			interpolate = answer == QMessageBox.StandardButton.Yes
		self.statusBar().showMessage("Tilting and symmetrizing the JRES ...")
		QApplication.processEvents()
		f2 = np.asarray(f2, dtype=float)
		tilt = jres_tilt_interp(f2, f1_ppm, JRES) if interpolate else jres_tilt(f2, f1_ppm, JRES)
		JRES = jres_symmetrize(tilt).astype(np.float32)
		n_out = int(np.isnan(JRES).sum())
		if n_out:                                    # interp2: NaN outside the spectrum -> 0
			np.nan_to_num(JRES, copy=False)
		self.jres_mode = {"tilted": True, "interpolated": interpolate}
		return f2.astype(np.float32), JRES

	def mode_text(self):
		mode = getattr(self, "jres_mode", {"tilted": False})
		if not mode["tilted"]:
			return "ntJRES (not tilted)"
		return ("tilted + symmetrized, " +
				("with interpolation" if mode["interpolated"] else "without interpolation"))

	def tilt_mode_changed(self, checked):
		if hasattr(self, "JRES") and checked != getattr(self, "jres_mode", {}).get("tilted", False):
			self.statusBar().showMessage(
				("Tilt + symmetrize" if checked else "Non-tilted JRES") +
				" selected: press Load data again to apply it")

	#------------------------F1 axis (ppm -> Hz)-----------------------
	def compute_f1_axis(self):
		"""F1 (Hz) = F1 (ppm) x spectrometer frequency (MHz)."""
		freq = self.get_freq() or getattr(self, "spec_freq", None)
		f1_looks_ppm = np.abs(self.f1_raw).max() < 1.0   # JRES F1 in ppm is tiny (e.g. ±0.08)
		if f1_looks_ppm and freq:
			self.spec_freq = freq
			self.f1_axis = self.f1_raw * freq
		else:
			# Already in Hz (large values): keep as it is
			self.f1_axis = self.f1_raw.copy()
		return True

	def f1_label(self):
		if np.abs(self.f1_axis).max() < 1.0:
			return 'F1 (ppm)'
		return 'F1 (Hz)'

	def replot_if_loaded(self):
		"""Enter in the frequency or contour box: update the plot if data exist."""
		if hasattr(self, "mean_jres"):
			self.compute_f1_axis()
			self.compute_mean_contours()      # F1 in Hz may have changed
			if self.driver_peak.currentData() is not None and hasattr(self, "stocsy_cov"):
				self.plot_stocsy_2d()
			else:
				self.plot_jres_contour(keep_view=True)

	#------------------------Contour plot-----------------------
	#------------------------Common plot helpers-----------------------
	def start_plot(self):
		"""Clear the plot. Returns the current view range (or None) to keep the zoom."""
		keep = self.view.getViewBox().viewRange() if hasattr(self, "mean_contours") else None
		self.view.clear()
		self.sel_rect = None
		self.driver_mark = None
		self.measure_items = []
		self.first_point = None
		self.remove_colorbar()
		return keep

	def finish_plot(self, keep_range=None, show_peaks=True):
		"""Axes, view range, contour visibility and (optionally) peak markers."""
		for side in ('bottom', 'left', 'top', 'right'):   # full frame (box on)
			self.view.showAxis(side)
		self.view.setLabel('bottom', 'F2 (ppm)')
		self.view.setLabel('left', self.f1_label())
		vb = self.view.getViewBox()
		vb.invertX(True)
		vb.invertY(True)                 # like ax.YDir = 'reverse' in nmrContourPlot.m
		if keep_range is None:
			vb.autoRange()
			self.original_view = vb.viewRange()
		else:
			vb.setRange(xRange=keep_range[0], yRange=keep_range[1], padding=0)
		self.update_contours()

		# view.clear() removed the peak markers: draw them again.
		# Mean JRES: shown. STOCSY: hidden (tick 'Peaks' to see them on the STOCSY).
		self.set_peaks_check(show_peaks)
		self.peaks_scatter = None
		if getattr(self, "peaks", None) is not None:
			self.draw_peaks()

	def remove_colorbar(self):
		"""Hide the colour bars. They stay in the layout, so the space on the right
		is always kept and the plot box has the same size in every view."""
		for cb in self.colorbars().values():
			cb.setOpacity(0)          # invisible but still in the layout (setVisible would free the space)

	def make_colorbar(self, view):
		cb = self.colorbars()[id(view)]
		cb.setOpacity(1)
		return cb

	def colorbars(self):
		"""One colour bar per plot (1D and 2D), created the first time and then reused."""
		if not hasattr(self, "_colorbars"):
			self._colorbars = {}
			for view in (self.view, self.view1d):
				cb = pg.ColorBarItem(values=(0, 1),
									 colorMap=pg.ColorMap(np.linspace(0, 1, len(COCOA_CMAP)),
														  (COCOA_CMAP * 255).astype(np.uint8)),
									 interactive=False, width=15, label="r")
				view.getPlotItem().layout.addItem(cb, 2, 3)
				cb.setOpacity(0)
				self._colorbars[id(view)] = cb
		return self._colorbars

	#------------------------JRES contour plot-----------------------
	def compute_mean_contours(self):
		"""Contour lines of the mean JRES, computed once per data set (or F1 change)
		and reused, so drawing them under the STOCSY is fast."""
		data = self.mean_jres
		# What you see at the start: levels from the 95th percentile up (as before)
		start = np.percentile(data, 95)
		if start <= 0:
			start = data.max() * 0.01
		# Levels also exist BELOW that, down to the 80th percentile (about the baseline),
		# so the mouse wheel (down) can still show the small peaks under the start level
		low = np.percentile(data, 80)
		if not 0 < low < start:
			low = start / 1.3 ** 6
		n = int(np.ceil(np.log(max(data.max(), start) / low) / np.log(1.3))) + 1
		self.mean_levels = low * (1.3 ** np.arange(min(max(n, 10), 80)))   # log-spaced, x1.3
		self.mean_threshold = start
		gen = contourpy.contour_generator(self.f2_axis, self.f1_axis, data,
										  line_type=contourpy.LineType.Separate)
		self.mean_segments = []
		for lev in self.mean_levels:
			lines = [l for l in gen.lines(lev) if len(l) > 1]
			if not lines:
				self.mean_segments.append(None)
				continue
			# All lines of this level in one curve, separated by NaN (faster drawing)
			xs = np.concatenate([np.append(l[:, 0], np.nan) for l in lines])
			ys = np.concatenate([np.append(l[:, 1], np.nan) for l in lines])
			self.mean_segments.append((xs, ys))

	def draw_mean_contours(self):
		"""Grey mean JRES contours, behind everything else."""
		pen = pg.mkPen(MEAN_GRAY, width=1)
		self.mean_contours = []
		for seg in self.mean_segments:
			if seg is None:
				self.mean_contours.append(None)
				continue
			curve = pg.PlotCurveItem(seg[0], seg[1], connect="finite", pen=pen)
			curve.setZValue(-10)
			self.view.addItem(curve)
			self.mean_contours.append([curve])

	def plot_jres_contour(self, keep_view=False):
		keep = self.start_plot()
		tilted = getattr(self, "jres_mode", {}).get("tilted", False)
		self.view.setTitle("Mean JRES (tilted + symmetrized)" if tilted else "Mean JRES")
		self.stocsy_contours, self.stocsy_levels = [], []
		self.stocsy_shown = False
		self.draw_mean_contours()

		self.finish_plot(keep if keep_view else None)
		self.plot_1d_sum()
		if not keep_view:
			self.set_pan_mode()

	def update_contours(self, *args):
		"""Visibility of both contour sets: the Show check boxes and each wheel threshold."""
		show_mean = self.show_mean_check.isChecked()
		show_stocsy = self.show_stocsy_check.isChecked()
		for level, items in zip(getattr(self, "mean_levels", []), getattr(self, "mean_contours", [])):
			if items:
				visible = show_mean and bool(level >= self.mean_threshold)
				for item in items:
					item.setVisible(visible)
		for level, items in zip(getattr(self, "stocsy_levels", []), getattr(self, "stocsy_contours", [])):
			if items:
				visible = show_stocsy and bool(level >= self.stocsy_threshold)
				for item in items:
					item.setVisible(visible)

	#------------------------STOCSY 2D (COCOA-POD)-----------------------
	def fill_driver_list(self):
		"""Driver peak list = picked peaks, sorted by chemical shift."""
		self.driver_peak.clear()
		self.driver_peak.addItem("Driver peak")
		self.stocsy_row = None     # a new peak list needs a new Analysis
		for row, pk in self.peaks.sort_values("F2_ppm", ascending=False).iterrows():
			self.driver_peak.addItem(f"{pk.F2_ppm:.4f} ppm | {pk.F1_Hz:.2f} Hz", userData=row)

	def stocsy(self, X, idx):
		"""Covariance and Pearson correlation of variable idx with all variables,
		same as stocsy.m. X: samples x variables (n x p), the stretched spectra.
		Done in blocks of variables so big JRES sets do not run out of memory."""
		n, p = X.shape
		chunk = max(1000, int(2e7 // n))         # about 160 MB per block
		d = X[:, idx].astype(np.float64)
		dc = d - d.mean()                       # centred driver
		std_d = dc.std(ddof=1)
		cov = np.empty(p, dtype=np.float64)
		std = np.empty(p, dtype=np.float64)
		for a in range(0, p, chunk):
			B = X[:, a:a + chunk].astype(np.float64)
			B -= B.mean(axis=0)                 # centred block
			cov[a:a + chunk] = (dc @ B) / (n - 1)
			std[a:a + chunk] = np.sqrt((B * B).sum(axis=0) / (n - 1))
		with np.errstate(divide="ignore", invalid="ignore"):
			corr = cov / (std * std_d)
		return cov, np.nan_to_num(corr)

	def select_driver(self, *args):
		"""Step 1 (like Driver_peak_Callback): mark the selected driver peak."""
		if not hasattr(self, "JRES"):
			return
		row = self.driver_peak.currentData()
		if row is None:
			# "Driver peak" title selected: back to the mean JRES, same zoom
			if hasattr(self, "mean_contours"):
				self.plot_jres_contour(keep_view=True)
				self.statusBar().showMessage("Mean JRES  |  choose a driver peak")
			return

		pk = self.peaks.loc[row]
		if getattr(self, "driver_mark", None) is not None:
			self.view.removeItem(self.driver_mark)
		self.driver_mark = pg.ScatterPlotItem(
			[self.f2_axis[int(pk["i_f2"])]], [self.f1_axis[int(pk["i_f1"])]],
			symbol='o', size=16, pen=pg.mkPen((0, 0, 255), width=3), brush=pg.mkBrush(None))
		self.driver_mark.setZValue(55)
		self.view.addItem(self.driver_mark)
		self.statusBar().showMessage(
			f"Driver: {pk.F2_ppm:.4f} ppm, {pk.F1_Hz:.2f} Hz  |  press Analysis")

	def run_analysis(self):
		"""Step 2 (like analysis_STOCSY_Callback): STOCSY with the stretched spectra."""
		if not hasattr(self, "JRES"):
			QMessageBox.warning(self, "Warning", "Load JRES spectra first")
			return
		if getattr(self, "peaks", None) is None:
			QMessageBox.warning(self, "Warning", "Set a Peak threshold (Enter) before pressing Analysis")
			return
		row = self.driver_peak.currentData()
		if row is None:
			QMessageBox.warning(self, "Warning", "Select a Driver peak before pressing Analysis")
			return
		nf1, nf2, n = self.JRES.shape
		if n < 3:
			QMessageBox.warning(self, "Warning", "STOCSY needs at least 3 spectra")
			return

		pk = self.peaks.loc[row]
		i1, i2 = int(pk["i_f1"]), int(pk["i_f2"])

		# 1) Stretch: n x (F1*F2), each row is one unfolded 2D spectrum  (temp' in MATLAB)
		#    (.T of a reshape is a view: no extra memory)
		self.statusBar().showMessage("Computing STOCSY ...")
		QApplication.processEvents()
		X = self.JRES.reshape(nf1 * nf2, n).T
		idx = i1 * nf2 + i2            # driver linear index (row-major; MATLAB uses column-major)

		# 2) Covariance and correlation of the driver with all variables
		cov, corr = self.stocsy(X, idx)

		# 3) Rebuild the 2D (F1 x F2)
		self.stocsy_cov = cov.reshape(nf1, nf2)
		self.stocsy_corr = corr.reshape(nf1, nf2)
		self.stocsy_driver = (i1, i2)
		self.stocsy_row = row

		self.statusBar().showMessage(
			f"STOCSY computed for {pk.F2_ppm:.4f} ppm, {pk.F1_Hz:.2f} Hz  |  press Plot")

	def plot_stocsy_clicked(self):
		"""Step 3 (like PLOT_STOCSY_Callback)."""
		if not hasattr(self, "stocsy_cov"):
			QMessageBox.information(self, "STOCSY", "Calculate STOCSY pressing Analysis. After that press Plot")
			return
		if self.driver_peak.currentData() != self.stocsy_row:
			QMessageBox.information(self, "STOCSY", "The driver peak changed: press Analysis again")
			return
		self.statusBar().showMessage("Drawing STOCSY ...")
		QApplication.processEvents()
		self.plot_stocsy_2d()

	def get_corr_threshold(self):
		"""Correlation threshold from the box (None = no filter). Checks 0-1, like MATLAB."""
		text = self.corr_threshold.text().strip().replace(",", ".")
		if not text:
			return None
		try:
			r = float(text)
		except ValueError:
			QMessageBox.warning(self, "Warning", "Corr threshold must be a number between 0 and 1")
			self.corr_threshold.setText("0.5")
			return 0.5
		if r > 1 or r < 0:
			QMessageBox.warning(self, "Warning", "Corr threshold must be between 0 and 1")
			self.corr_threshold.setText("0.5")
			return 0.5
		return r

	def corr_threshold_changed(self):
		"""Enter in Corr threshold or Contours: apply the filter to the STOCSY."""
		self.get_corr_threshold()          # validate the value now
		if hasattr(self, "stocsy_cov") and self.driver_peak.currentData() == self.stocsy_row \
				and self.stocsy_row is not None:
			self.plot_stocsy_2d()
		else:
			self.statusBar().showMessage("Corr threshold saved: it will be used when you press Plot")

	def plot_stocsy_2d(self):
		"""Pseudo-JRES of the STOCSY, as nmrContourPlot(f2, f1, cov, corr, 'ncont', n):
		- contour shape: covariance scaled to 0-1, ncont levels linspace(0, 1, ncont)
		- colour: correlation interpolated on each contour point (interp2), caxis [0 1]
		- Corr threshold: hides the contour parts with r below it, like ZLim [thr 1]
		- F1 axis reversed, like ax.YDir = 'reverse'"""
		r_min = self.get_corr_threshold()
		try:
			ncont = max(3, int(self.ncont_c.text()))
		except ValueError:
			ncont = 20                       # defaultncont in nmrContourPlot.m

		keep = self.start_plot()
		cov = np.nan_to_num(self.stocsy_cov)
		corr = np.nan_to_num(self.stocsy_corr)
		f1, f2 = self.f1_axis, self.f2_axis
		i1, i2 = self.stocsy_driver
		if cov.max() == cov.min():
			QMessageBox.warning(self, "STOCSY", "The covariance is flat (all values equal): nothing to draw")
			return

		# Scale covariance to 0-1 and linear levels, as in nmrContourPlot.m
		covn = (cov - cov.min()) / (cov.max() - cov.min())
		levels = np.linspace(0, 1, ncont)
		self.stocsy_levels = levels
		self.stocsy_threshold = levels[1]     # all levels visible; the wheel hides the low ones

		# Grey mean JRES underneath (its own wheel threshold is kept)
		self.draw_mean_contours()

		# Contours of the whole scaled covariance (contourc in nmrContourPlot.m).
		# The Corr threshold does NOT change the contours: it only hides the parts with
		# r below it, like ZLim = [threshold 1] in MATLAB (see the 'show' filter below).
		gen = contourpy.contour_generator(f2, f1, covn,
										  line_type=contourpy.LineType.ChunkCombinedOffset)

		n_colors = len(COCOA_CMAP)
		pens = [pg.mkPen(tuple(int(255 * c) for c in rgb), width=1) for rgb in COCOA_CMAP]   # LineWidth 1

		self.stocsy_contours = []
		for lev in levels:
			pts_chunks, off_chunks = gen.lines(lev)
			pts_chunks = [p for p in pts_chunks if p is not None]
			if not pts_chunks or lev in (0.0, 1.0):     # min / max level: no real contour
				self.stocsy_contours.append(None)
				continue
			# All contour lines of this level as small pieces between consecutive points
			x0l, y0l, x1l, y1l = [], [], [], []
			for pts, off in zip(pts_chunks, [o for o in off_chunks if o is not None]):
				valid = np.ones(len(pts) - 1, dtype=bool)
				valid[off[1:-1] - 1] = False             # do not join the end of one line to the next
				x0l.append(pts[:-1, 0][valid]); y0l.append(pts[:-1, 1][valid])
				x1l.append(pts[1:, 0][valid]);  y1l.append(pts[1:, 1][valid])
			x0, y0 = np.concatenate(x0l), np.concatenate(y0l)
			x1, y1 = np.concatenate(x1l), np.concatenate(y1l)
			if len(x0) == 0:
				self.stocsy_contours.append(None)
				continue

			# Colour of each piece = correlation there (interp2), like EdgeColor 'interp'
			r = 0.5 * (bilinear(corr, f2, f1, x0, y0) + bilinear(corr, f2, f1, x1, y1))
			show = np.ones(len(r), dtype=bool) if r_min is None else r >= r_min
			x0, y0, x1, y1, r = x0[show], y0[show], x1[show], y1[show], r[show]
			if len(x0) == 0:      # every piece of this level is below the Corr threshold
				self.stocsy_contours.append(None)
				continue
			# caxis([0 1]): r <= 0 takes the first colour, r = 1 the last
			cidx = np.round(np.clip(r, 0, 1) * (n_colors - 1)).astype(int)

			# One curve item per colour (pieces sorted by colour)
			order = np.argsort(cidx, kind="stable")
			cidx, x0, y0, x1, y1 = cidx[order], x0[order], y0[order], x1[order], y1[order]
			bounds = np.flatnonzero(np.diff(cidx)) + 1
			items = []
			for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(cidx)]):
				xs = np.empty(2 * (b - a)); ys = np.empty(2 * (b - a))
				xs[0::2], xs[1::2] = x0[a:b], x1[a:b]
				ys[0::2], ys[1::2] = y0[a:b], y1[a:b]
				item = pg.PlotCurveItem(xs, ys, connect="pairs", pen=pens[cidx[a]])
				self.view.addItem(item)
				items.append(item)
			self.stocsy_contours.append(items or None)

		# Driver peak marker
		driver = pg.ScatterPlotItem([f2[i2]], [f1[i1]], symbol='star', size=18,
									pen=pg.mkPen('k', width=1), brush=pg.mkBrush(255, 255, 0, 230))
		driver.setZValue(60)
		self.view.addItem(driver)

		# Colour bar for |r|
		self.colorbar = self.make_colorbar(self.view)

		tilted = self.jres_mode["tilted"]
		self.view.setTitle(f"STOCSY 2D{' (tilted + symmetrized)' if tilted else ''}  |  "
						   f"driver: {f2[i2]:.4f} ppm, {f1[i1]:.2f} Hz")
		self.stocsy_shown = True
		self.finish_plot(keep, show_peaks=False)   # no peak-picking markers on the STOCSY
		self.plot_1d_stocsy(r_min)
		self.statusBar().showMessage(
			f"STOCSY driver {f2[i2]:.4f} ppm, {f1[i1]:.2f} Hz  |  contours = covariance, "
			f"colour = correlation (0-1)" + (f"  |  filter: r < {r_min:g} removed" if r_min is not None else "")
			+ f"  |  {ncont} contours  |  wheel: choose STOCSY or Mean in the STOCSY panel")

	#------------------------1D panel (top)-----------------------
	def zoom_1d(self, sx, sy):
		"""Intensity zoom of the 1D (the ppm zoom comes from the 2D, linked axes).
		The baseline (0) stays fixed, so small peaks grow. Reset (View) undoes it."""
		vb = self.view1d.getViewBox()
		xr, yr = vb.viewRange()
		cx = 0.5 * (xr[0] + xr[1])
		cy = 0.0 if yr[0] <= 0 <= yr[1] else yr[0]
		if sy != 1:
			vb.disableAutoRange(axis='y')    # keep the manual intensity zoom
		vb.scaleBy((sx, sy), center=pg.QtCore.QPointF(cx, cy))

	def start_1d(self, ylabel):
		v = self.view1d
		v.clear()
		self.trace_scatter = None
		self.items_1d_jres, self.items_1d_stocsy = [], []
		for side in ('bottom', 'left', 'top', 'right'):   # full frame (box on)
			v.showAxis(side)
		v.getAxis('left').setStyle(showValues=False, tickLength=0)   # no numbers -> no ticks
		v.setLabel('left', ylabel)
		v.getViewBox().invertX(True)
		v.setAutoVisible(y=True)          # y range follows the visible ppm window
		v.enableAutoRange(axis='y')
		return v

	def colored_line(self, plot, x, y, c, width=1):
		"""Line coloured point by point with the correlation (like multiColorPlot.m / LineCollection)."""
		n_colors = len(COCOA_CMAP)
		cseg = 0.5 * (c[:-1] + c[1:])                       # colour of each segment
		cidx = np.round(np.clip(cseg, 0, 1) * (n_colors - 1)).astype(int)
		items = []
		for b in np.unique(cidx):
			k = np.flatnonzero(cidx == b)
			xs = np.empty(2 * len(k)); ys = np.empty(2 * len(k))
			xs[0::2], xs[1::2] = x[k], x[k + 1]
			ys[0::2], ys[1::2] = y[k], y[k + 1]
			rgb = tuple(int(255 * v) for v in COCOA_CMAP[b])
			item = pg.PlotCurveItem(xs, ys, connect="pairs", pen=pg.mkPen(rgb, width=width))
			plot.addItem(item)
			items.append(item)
		return items

	def plot_1d_sum(self):
		"""JRES shown: sum projection of the mean JRES over F1 (black)."""
		v = self.start_1d("Sum (norm.)")
		proj = self.mean_jres.sum(axis=0)
		m = proj.max() if proj.max() > 0 else 1
		self.items_1d_jres = [v.plot(self.f2_axis, proj / m, pen=pg.mkPen('k', width=1.5))]   # LineWidth 1.5
		v.setTitle("p-JRES (sum over F1)")
		self.update_1d_visibility()

	def plot_1d_stocsy(self, r_min):
		"""STOCSY shown: p-(ntJRES-STOCSY), as PLOT_STOCSY_Callback.m:
		- covariance rebuilt: zero where corr < threshold, then SUM over F1
		- correlation rebuilt: zero where corr < threshold, then MAX over F1 (line colour)
		- grey: sum projection of the mean JRES. Both normalised to 1 at the driver."""
		v = self.start_1d("Cov. & Int.")
		cov = np.nan_to_num(self.stocsy_cov)
		corr = np.clip(np.nan_to_num(self.stocsy_corr), 0, None)   # jres_corr(jres_corr<0)=0
		thr = r_min if r_min is not None else 0.0
		keep = corr >= thr
		p_cov = np.where(keep, cov, 0).sum(axis=0)
		p_corr = np.where(keep, corr, 0).max(axis=0)
		proj = self.mean_jres.sum(axis=0)
		i1, i2 = self.stocsy_driver
		f2 = self.f2_axis

		def norm(a):
			d = a[i2] if a[i2] != 0 else np.abs(a).max()
			return a / d if d else a

		self.p_cov, self.p_corr = p_cov, p_corr                  # kept for export / database
		self.p_cov_plot = norm(p_cov)                            # the trace drawn in the 1D
		self.peaks_trace = None                                  # new STOCSY: pick the peaks again
		self.items_1d_jres = [v.plot(f2, norm(proj), pen=pg.mkPen((170, 170, 170), width=1))]   # 1D JRES (grey)
		self.items_1d_stocsy = self.colored_line(v, f2, norm(p_cov), p_corr, width=1.5)   # LineWidth 1.5
		drv = pg.ScatterPlotItem([f2[i2]], [1.0], symbol='o', size=10,
								 pen=pg.mkPen((0, 0, 255), width=2), brush=pg.mkBrush(None))
		v.addItem(drv)
		self.items_1d_stocsy.append(drv)             # the driver goes with the 1D STOCSY
		self.colorbar1d = self.make_colorbar(v)    # same width as the 2D -> axes aligned
		kind = "tJRES" if self.jres_mode["tilted"] else "ntJRES"
		v.setTitle(f"p-({kind}-STOCSY): sum of covariance, colour = max correlation")
		self.update_1d_visibility()

	def wheelEvent(self, ev, axis=None):
		"""Wheel up hides low contour levels, wheel down shows more. It acts only on the
		set chosen in 'Wheel' (STOCSY or Mean). With only the JRES on screen it acts on the mean."""
		if not hasattr(self, "mean_contours"):  # nothing loaded yet
			ev.ignore()
			return
		factor = 1.2 if ev.delta() > 0 else 0.8
		if self.stocsy_shown and self.wheel_stocsy_check.isChecked():
			self.stocsy_threshold *= factor
		else:
			self.mean_threshold *= factor
		self.update_contours()
		ev.accept()

	#------------------------Zoom / view-----------------------
	def zoom_step(self, sx, sy):
		self.view.getViewBox().scaleBy((sx, sy))  # zoom around the center

	def set_pan_mode(self):
		self.reset_buttons()
		self.zoom_axis = None
		self.btn_pan.setChecked(True)
		vb = self.view.getViewBox()
		vb.setMouseMode(pg.ViewBox.PanMode)
		vb.setMouseEnabled(x=True, y=True)
		self.view.setCursor(Qt.CursorShape.OpenHandCursor)

	def set_zoom_mode(self, axis=None):
		"""axis=None: box zoom, 'x': horizontal only, 'y': vertical only."""
		self.reset_buttons()
		self.zoom_axis = axis
		{None: self.btn_zoom, 'x': self.btn_hzoom, 'y': self.btn_vzoom}[axis].setChecked(True)
		vb = self.view.getViewBox()
		vb.setMouseMode(pg.ViewBox.RectMode)
		vb.setMouseEnabled(x=True, y=True)
		cursors = {None: Qt.CursorShape.CrossCursor,
				   'x': Qt.CursorShape.SizeHorCursor,
				   'y': Qt.CursorShape.SizeVerCursor}
		self.view.setCursor(cursors[axis])

	def reset_buttons(self):
		for b in (self.btn_pan, self.btn_zoom, self.btn_hzoom, self.btn_vzoom, self.btn_measure):
			b.setChecked(False)
		self.measure_active = False
		self.first_point = None

	def mouse_drag(self, ev, axis=None):
		"""Horizontal / vertical zoom by dragging; other modes use pyqtgraph's default."""
		if self.zoom_axis is None or ev.button() != Qt.MouseButton.LeftButton:
			return self._orig_drag(ev, axis)

		ev.accept()
		vb = self.view.getViewBox()
		p0 = vb.mapSceneToView(ev.buttonDownScenePos())
		p1 = vb.mapSceneToView(ev.scenePos())
		xr, yr = vb.viewRange()

		if self.zoom_axis == 'x':   # full height band, selected ppm range
			x0, x1 = sorted((p0.x(), p1.x()))
			rect = QRectF(x0, yr[0], x1 - x0, yr[1] - yr[0])
		else:                       # full width band, selected Hz range
			y0, y1 = sorted((p0.y(), p1.y()))
			rect = QRectF(xr[0], y0, xr[1] - xr[0], y1 - y0)

		if ev.isFinish():
			if self.sel_rect is not None:
				self.view.removeItem(self.sel_rect)
				self.sel_rect = None
			if self.zoom_axis == 'x' and rect.width() > 0:
				vb.setXRange(rect.left(), rect.right(), padding=0)
			elif self.zoom_axis == 'y' and rect.height() > 0:
				vb.setYRange(rect.top(), rect.bottom(), padding=0)
		else:
			if self.sel_rect is None:
				self.sel_rect = QGraphicsRectItem()
				self.sel_rect.setPen(pg.mkPen((255, 0, 0), width=1))
				self.sel_rect.setBrush(pg.mkBrush(255, 0, 0, 40))
				self.sel_rect.setZValue(100)
				self.view.addItem(self.sel_rect)
			self.sel_rect.setRect(rect)

	def reset_view(self):
		self.view1d.enableAutoRange(axis='y')
		if hasattr(self, "original_view"):
			self.view.getViewBox().setRange(
				xRange=self.original_view[0],
				yRange=self.original_view[1],
				padding=0)
		self.set_pan_mode()

	#------------------------Peak picking-----------------------
	def peak_picking(self):
		"""Local maxima of the JRES sum spectrum above a threshold (% of the max)."""
		if not hasattr(self, "sum_jres"):
			QMessageBox.warning(self, "Warning", "Load JRES spectra first")
			return
		try:
			thr_pct = float(self.peak_threshold.text().replace(",", "."))
		except ValueError:
			QMessageBox.critical(self, "Error", "Enter a numeric peak threshold (%), e.g. 5")
			return
		if not 0 < thr_pct <= 100:
			QMessageBox.warning(self, "Warning", "Peak threshold must be between 0 and 100 %")
			return

		data = self.sum_jres
		threshold = data.max() * thr_pct / 100

		# A point is a peak if it is the maximum of its 3 x 3 neighbourhood
		local_max = (data == maximum_filter(data, size=3, mode="constant", cval=-np.inf))
		local_max &= data > threshold
		local_max[[0, -1], :] = False     # ignore the borders
		local_max[:, [0, -1]] = False

		i1, i2 = np.nonzero(local_max)
		order = np.argsort(data[i1, i2])[::-1]    # strongest first
		i1, i2 = i1[order], i2[order]

		self.peaks = pd.DataFrame({
			"F2_ppm": self.f2_axis[i2],
			"F1_Hz": self.f1_axis[i1],
			"intensity": data[i1, i2],
			"i_f1": i1,
			"i_f2": i2,
		})
		self.set_peaks_check(True)      # new peaks: show them
		self.draw_peaks()

		# Peaks as options for the STOCSY driver peak
		self.fill_driver_list()

		self.statusBar().showMessage(
			f"Peak picking: {len(self.peaks)} peaks above {thr_pct:g} % of the maximum "
			f"(JRES sum spectrum)")
		if len(self.peaks) == 0:
			QMessageBox.information(self, "Peak picking", "No peaks found: try a lower threshold")

	def draw_peaks(self):
		if getattr(self, "peaks_scatter", None) is not None:
			self.view.removeItem(self.peaks_scatter)
		# Peak positions follow the current F1 axis (Hz) using the stored indices
		x = self.f2_axis[self.peaks["i_f2"].to_numpy()]
		y = self.f1_axis[self.peaks["i_f1"].to_numpy()]
		self.peaks["F1_Hz"] = y
		self.peaks_scatter = pg.ScatterPlotItem(
			x, y, symbol='o', size=7,
			pen=pg.mkPen((140, 0, 0), width=1),      # border: dark red
			brush=pg.mkBrush(255, 0, 0, 200))        # fill: red (R, G, B, transparency)
		self.peaks_scatter.setZValue(40)
		self.peaks_scatter.setVisible(self.show_peaks_check.isChecked())
		self.view.addItem(self.peaks_scatter)

	def set_peaks_check(self, checked):
		"""Change the 'Peaks' check box from the code, without redrawing twice."""
		self.show_peaks_check.blockSignals(True)
		self.show_peaks_check.setChecked(checked)
		self.show_peaks_check.blockSignals(False)

	def update_1d_visibility(self, *args):
		"""1D panel: 1D JRES projection and 1D STOCSY trace (+ driver, green peaks).
		Hidden items are not saved with Save fig."""
		show_jres = self.show_1d_jres_check.isChecked()
		show_stocsy = self.show_1d_stocsy_check.isChecked()
		for item in getattr(self, "items_1d_jres", []):
			item.setVisible(show_jres)
		for item in getattr(self, "items_1d_stocsy", []):
			item.setVisible(show_stocsy)
		if getattr(self, "trace_scatter", None) is not None:
			self.trace_scatter.setVisible(show_stocsy)

	def update_peaks_visibility(self, *args):
		if getattr(self, "peaks_scatter", None) is not None:
			self.peaks_scatter.setVisible(self.show_peaks_check.isChecked())

	#------------------------Database: peaks of the 1D STOCSY-----------------------
	def read_threshold(self, box, default, low, high, name):
		"""Number from a box; empty -> default (written in the box). None if wrong."""
		text = box.text().strip().replace(",", ".")
		if not text:
			box.setText(f"{default:g}")
			return default
		try:
			value = float(text)
		except ValueError:
			QMessageBox.warning(self, "Warning", f"{name} must be a number between {low:g} and {high:g}")
			return None
		if not low <= value <= high:
			QMessageBox.warning(self, "Warning", f"{name} must be between {low:g} and {high:g}")
			return None
		return value

	def peak_picking_1d(self):
		"""Peaks of the 1D STOCSY (p-ntJRES-STOCSY, top panel): height above the Cov.
		threshold (% of the 1D maximum) and correlation above the Corr. threshold."""
		if not self.stocsy_shown or getattr(self, "p_cov_plot", None) is None:
			QMessageBox.warning(self, "Warning", "Plot the STOCSY first (Analysis, then Plot)")
			return
		cov_pct = self.read_threshold(self.covpeak_threshold, 5, 0, 100, "Cov. Threshold (%)")
		r_min = self.read_threshold(self.corrpeak_threshold, 0.5, 0, 1, "Corr. Threshold")
		if cov_pct is None or r_min is None:
			return

		y = self.p_cov_plot
		height = np.nanmax(y) * cov_pct / 100
		idx, _ = find_peaks(y, height=height)
		idx = idx[self.p_corr[idx] >= r_min]
		idx = idx[np.argsort(self.f2_axis[idx])[::-1]]           # high to low ppm
		self.peaks_trace = self.f2_axis[idx]                     # like peaks_trace in MATLAB

		v = self.view1d
		if getattr(self, "trace_scatter", None) is not None:
			v.removeItem(self.trace_scatter)
		self.trace_scatter = pg.ScatterPlotItem(
			self.f2_axis[idx], y[idx], symbol='o', size=11,
			pen=pg.mkPen((0, 160, 0), width=2), brush=pg.mkBrush(None))   # green circles
		self.trace_scatter.setZValue(30)
		v.addItem(self.trace_scatter)
		self.trace_scatter.setVisible(self.show_1d_stocsy_check.isChecked())

		self.statusBar().showMessage(
			f"1D STOCSY peak picking: {len(idx)} peaks (cov > {cov_pct:g} % of max, r > {r_min:g})"
			+ ("  |  choose a Public database to search them" if len(idx) else ""))
		if len(idx) == 0:
			QMessageBox.information(self, "Peak picking", "No peaks found: try lower thresholds")

	def stocsy_name(self, kind, ext):
		"""Default file name with the driver, e.g. COCOA_1D_STOCSY_driver_1.4904ppm_3.66Hz.csv"""
		i1, i2 = self.stocsy_driver
		if getattr(self, "jres_mode", {}).get("tilted"):
			kind += "_tilt"                          # e.g. COCOA_2D_tilt_STOCSY_driver_...
		return (f"COCOA_{kind}_STOCSY_driver_{self.f2_axis[i2]:.4f}ppm_"
				f"{self.f1_axis[i1]:.2f}Hz.{ext}")

	def save_1d_stocsy(self):
		"""1D STOCSY trace (the one used for the peak picking) in the format of the
		STOCSY 1D app: f2 (ppm), Correlation, Covariance. NMRMultiDB loads it as STOCSY 1H."""
		if not self.stocsy_shown or getattr(self, "p_cov", None) is None:
			QMessageBox.warning(self, "Warning", "Plot the STOCSY first (Analysis, then Plot)")
			return
		path, _ = QFileDialog.getSaveFileName(
			self, "Save 1D STOCSY trace", self.stocsy_name("1D", "csv"),
			"CSV files (*.csv);;All files (*)")
		if not path:
			return
		df = pd.DataFrame({
			"f2 (ppm)": self.f2_axis,
			"Correlation": self.p_corr,         # max correlation over F1 (line colour)
			"Covariance": self.p_cov,           # covariance summed over F1 (line height)
		})
		df.to_csv(path, index=False)
		self.statusBar().showMessage(f"1D STOCSY saved: {path}  |  load it in NMRMultiDB as STOCSY 1H")

	def save_2d_stocsy(self):
		"""2D STOCSY (F1 x F2) in a MATLAB .mat file."""
		if not hasattr(self, "stocsy_cov") or self.stocsy_row is None:
			QMessageBox.warning(self, "Warning", "Compute the STOCSY first (Analysis)")
			return
		path, _ = QFileDialog.getSaveFileName(
			self, "Save 2D STOCSY", self.stocsy_name("2D", "mat"),
			"MATLAB files (*.mat);;All files (*)")
		if not path:
			return
		from scipy.io import savemat
		i1, i2 = self.stocsy_driver
		savemat(path, {
			"stocsy_cov": self.stocsy_cov,      # covariance, F1 x F2
			"stocsy_corr": self.stocsy_corr,    # correlation, F1 x F2
			"jres_f1": self.f1_raw,             # F1 as loaded (same names as the input .mat)
			"jres_f1_Hz": self.f1_axis,         # F1 in Hz
			"jres_f2": self.f2_axis,            # F2 (ppm)
			"driver_ppm": float(self.f2_axis[i2]),
			"driver_Hz": float(self.f1_axis[i1]),
			"spectrometer_MHz": float(getattr(self, "spec_freq", 0) or 0),
			# how the JRES were processed (CSMDB in NMRMultiDB needs the tilted one)
			"tilted": int(self.jres_mode["tilted"]),
			"symmetrized": int(self.jres_mode["tilted"]),
			"interpolated": int(self.jres_mode["interpolated"]),
		}, do_compression=True)
		self.statusBar().showMessage(f"2D STOCSY saved ({self.mode_text()}): {path}")

	def open_nmrmultidb(self):
		"""Open NMRMultiDB in its own window. It is looked for in the folder of this file
		and started there, so it also finds its database (Compounds_nmr_info.db)."""
		folder = os.path.dirname(os.path.abspath(__file__))
		path = os.path.join(folder, NMRMULTIDB_FILE)
		if not os.path.isfile(path):
			QMessageBox.warning(self, "NMRMultiDB",
								f"{NMRMULTIDB_FILE} was not found in:\n{folder}\n\n"
								"Put it in the same folder as COCOA-POD.")
			return
		subprocess.Popen([sys.executable, path], cwd=folder)
		self.statusBar().showMessage("Opening NMRMultiDB ...")

	def open_public_database(self, *args):
		"""Copy the picked peaks to the clipboard and open the peak search page."""
		name = self.db_c.currentText()
		peaks = getattr(self, "peaks_trace", None)
		if peaks is None or len(peaks) == 0:
			QMessageBox.information(self, "Public database",
									"Peak picking was not executed.\n"
									"Plot the STOCSY and press Peak picking (Database panel).")
			return
		text = "\n".join(f"{p:.3f}" for p in peaks)
		QApplication.clipboard().setText(text)
		QDesktopServices.openUrl(QUrl(PUBLIC_DATABASES[name]))
		self.statusBar().showMessage(
			f"{len(peaks)} peaks copied to the clipboard  |  {name} opened in the browser: "
			"paste them in the peak list (Ctrl+V)")

	#------------------------J-coupling measurement-----------------------
	def toggle_measure(self, checked):
		if not checked:
			self.set_pan_mode()
			return
		if not hasattr(self, "mean_jres"):
			QMessageBox.warning(self, "Warning", "Load JRES spectra first")
			self.btn_measure.setChecked(False)
			return
		self.set_pan_mode()                 # clicks measure, drags still pan
		self.btn_pan.setChecked(False)
		self.btn_measure.setChecked(True)
		self.measure_active = True
		self.view.setCursor(Qt.CursorShape.CrossCursor)
		self.statusBar().showMessage("Measure J: click the first peak")

	def get_freq(self):
		"""Spectrometer frequency in MHz from the box, or None."""
		try:
			f = float(self.freq_c.text())
			return f if f > 0 else None
		except ValueError:
			return None

	def snap_to_peak(self, x, y):
		"""Move (F2, F1) to the maximum of the mean spectrum nearby.
		The search window is 1.5% of the visible range, so it gets finer when zoomed in."""
		f1, f2 = self.f1_axis, self.f2_axis
		xr, yr = self.view.getViewBox().viewRange()
		w2 = max(2, int(0.015 * abs(xr[1] - xr[0]) / abs(f2[1] - f2[0])))
		w1 = max(1, int(0.015 * abs(yr[1] - yr[0]) / abs(f1[1] - f1[0])))
		i2 = int(np.argmin(np.abs(f2 - x)))
		i1 = int(np.argmin(np.abs(f1 - y)))
		a1, b1 = max(0, i1 - w1), min(len(f1), i1 + w1 + 1)
		a2, b2 = max(0, i2 - w2), min(len(f2), i2 + w2 + 1)
		sub = self.mean_jres[a1:b1, a2:b2]
		k1, k2 = np.unravel_index(np.argmax(sub), sub.shape)
		return float(f2[a2 + k2]), float(f1[a1 + k1])

	def measure_click(self, ev):
		if not self.measure_active or ev.button() != Qt.MouseButton.LeftButton:
			return
		vb = self.view.getViewBox()
		if not vb.sceneBoundingRect().contains(ev.scenePos()):
			return                          # click outside the plot
		p = vb.mapSceneToView(ev.scenePos())
		click_x, click_y = p.x(), p.y()
		x, y = click_x, click_y
		if self.snap_check.isChecked():
			x, y = self.snap_to_peak(x, y)

		point_items = self.draw_point(click_x, click_y, x, y)

		if self.first_point is None:
			self.first_point = (x, y)
			self.first_point_items = point_items   # removed if Esc is pressed
			self.statusBar().showMessage(
				f"Peak 1: {x:.4f} ppm, {y:.2f} — click the second peak (Esc to cancel)")
			return

		# Second point: measure
		x0, y0 = self.first_point
		self.first_point = None
		freq = self.get_freq()
		f1_in_hz = self.f1_label() == 'F1 (Hz)'

		d_f2_ppm = abs(x - x0)
		d_f1 = abs(y - y0)

		# F1 distance (J)
		if f1_in_hz:
			j_txt = f"ΔF1 = {d_f1:.2f} Hz"
		elif freq:
			j_txt = f"ΔF1 = {d_f1 * freq:.2f} Hz"
		else:
			j_txt = f"ΔF1 = {d_f1:.5f} ppm"

		# F2 distance
		f2_txt = f"ΔF2 = {d_f2_ppm:.4f} ppm"
		if freq:
			f2_txt += f" ({d_f2_ppm * freq:.2f} Hz)"

		label = pg.TextItem(f"{j_txt}\n{f2_txt}", color=(180, 0, 0),
							anchor=(0, 1), fill=pg.mkBrush(255, 255, 255, 210),
							border=pg.mkPen((180, 0, 0)))
		label.setPos(max(x0, x), min(y0, y))   # top-left of the pair (both axes are inverted)
		label.setZValue(51)
		self.view.addItem(label)
		self.measure_items.append(label)

		msg = f"{j_txt}   |   {f2_txt}"
		if not freq:
			msg += "   (enter spectrometer MHz to get Hz in F2)"
		self.statusBar().showMessage(msg)

	def draw_point(self, click_x, click_y, x, y):
		"""Mark the selected peak with a filled circle. If snapping moved the point,
		also show where the mouse clicked (red circle)."""
		items = []
		moved = (click_x, click_y) != (x, y)
		if moved:
			click_mark = pg.ScatterPlotItem([click_x], [click_y], symbol='o', size=9,
											pen=pg.mkPen((140, 0, 0), width=1.5),
											brush=pg.mkBrush(255, 0, 0, 200))   # red inside
			items.append(click_mark)
		peak_mark = pg.ScatterPlotItem([x], [y], symbol='o', size=11,
									   pen=pg.mkPen((140, 0, 0), width=1.5),
									   brush=pg.mkBrush(255, 0, 0, 200))
		items.append(peak_mark)
		for z, item in enumerate(items):
			item.setZValue(50 + z)
			self.view.addItem(item)
		self.measure_items += items
		return items

	def clear_measurements(self):
		for item in self.measure_items:
			self.view.removeItem(item)
		self.measure_items = []
		self.first_point = None
		if self.measure_active:
			self.statusBar().showMessage("Measure J: click the first peak")

	def keyPressEvent(self, event):
		# Esc cancels a measurement that has only its first point
		if event.key() == Qt.Key.Key_Escape and self.first_point is not None:
			self.first_point = None
			for item in getattr(self, "first_point_items", []):   # remove the lone point
				self.view.removeItem(item)
				if item in self.measure_items:
					self.measure_items.remove(item)
			self.first_point_items = []
			self.statusBar().showMessage("Measure J: click the first peak")
		else:
			super().keyPressEvent(event)

	#------------------------Save figure-----------------------
	def figure_source(self, target):
		"""(widget, region of that widget, background colour) for each Save option."""
		central = self.centralWidget()      # the plots are rendered through the window,
		if target == "2D plot":             # so their region is used (QGraphicsView has
			return central, self.view.geometry(), Qt.GlobalColor.white      # its own render)
		if target == "1D plot":
			return central, self.view1d.geometry(), Qt.GlobalColor.white
		if target == "Whole window":
			return self, self.rect(), self.palette().window().color()
		# 1D + 2D: the area of the window that holds both plots
		return central, self.view1d.geometry().united(self.view.geometry()), Qt.GlobalColor.white

	def savefigure(self):
		"""Save fig.: choose what to save, the width (cm) and the dpi, then the file.
		.png / .tif / .jpg are images at that dpi; .pdf keeps the lines as vectors."""
		def size_of(target):
			region = self.figure_source(target)[1]
			return region.width(), region.height()

		dialog = SaveFigureDialog(self, size_of)
		if not dialog.exec():
			return
		target = dialog.target.currentText()
		width_cm, dpi = dialog.width_cm.value(), dialog.get_dpi()

		default = "COCOA_figure.png"
		if self.stocsy_shown:
			default = self.stocsy_name("figure", "png")
		path, _ = QFileDialog.getSaveFileName(
			self, "Save figure", default,
			"PNG (*.png);;TIFF (*.tif *.tiff);;JPEG (*.jpg);;PDF, vector (*.pdf)")
		if not path:
			return

		widget, region, background = self.figure_source(target)
		width_in = width_cm / 2.54
		height_in = width_in * region.height() / region.width()
		try:
			if path.lower().endswith(".pdf"):
				writer = QPdfWriter(path)
				writer.setResolution(dpi)
				writer.setPageSize(QPageSize(QSizeF(width_in * 25.4, height_in * 25.4),
											 QPageSize.Unit.Millimeter))
				writer.setPageMargins(QMarginsF(0, 0, 0, 0))
				painter = QPainter(writer)
				scale = writer.width() / region.width()
			else:
				px_w, px_h = round(width_in * dpi), round(height_in * dpi)
				image = QImage(px_w, px_h, QImage.Format.Format_ARGB32)
				image.fill(background)
				image.setDotsPerMeterX(round(dpi / 0.0254))     # the dpi is written in the file
				image.setDotsPerMeterY(round(dpi / 0.0254))
				painter = QPainter(image)
				scale = px_w / region.width()
			painter.setRenderHint(QPainter.RenderHint.Antialiasing)
			painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
			painter.scale(scale, scale)
			widget.render(painter, QPoint(0, 0), QRegion(region))
			painter.end()
			if not path.lower().endswith(".pdf"):
				if path.lower().endswith((".jpg", ".jpeg")):
					image = image.convertToFormat(QImage.Format.Format_RGB32)
				if not image.save(path, quality=95):
					raise OSError("this image format could not be written")
		except Exception as error:
			QMessageBox.critical(self, "Save figure", f"Could not save the figure:\n{error}")
			return
		self.statusBar().showMessage(
			f"Figure saved: {path}  |  {target}, {width_cm:.1f} x {height_in * 2.54:.1f} cm, {dpi} dpi")


def show_error(exc_type, exc_value, exc_tb):
	"""Show any error in a window and in the terminal, instead of failing silently."""
	import traceback
	text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
	print(text, file=sys.stderr)
	box = QMessageBox(QMessageBox.Icon.Critical, "COCOA-POD error",
					  f"{exc_type.__name__}: {exc_value}")
	box.setDetailedText(text)
	box.exec()


sys.excepthook = show_error

app = QApplication(sys.argv)
window = MainWindow()
window.show()
sys.exit(app.exec())