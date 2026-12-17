# DoggyBone3D - canine osteotomy planning and patient-specific cutting guides for 3D Slicer
# Copyright (c) 2026 Matthias Frank, Kleintierklinik Frank & Partner, Freiburg, Germany
# Based on BoneAngleMeter, Copyright (c) 2022 Juliette Burg Personnaz, Andreas Voigt
# (CTK, LMU Munich) - https://github.com/jburgp/BoneAngleMeter_public
# Licensed under the MIT License, see LICENSE in the repository root.

import logging
import re
import os
import qt, ctk, vtk, slicer
from slicer.ScriptedLoadableModule import *
from slicer.util import errorDisplay

import os.path as osp
import csv
import numpy as np
from copy import deepcopy
import locale   # (kept for compatibility; the process-wide C locale is NOT changed any more)


def _csv_decimal():
    """Decimal separator of the user's system (German: ',') - only used for the CSV files, so they
    open correctly in Excel; Slicer / VTK keep the C locale ('.')."""
    try:
        point = qt.QLocale.system().decimalPoint()
        point = str(point) if point is not None else "."
        return point if point in (",", ".") else "."
    except Exception:
        return "."


def _csv_number(value):
    return repr(float(value)).replace(".", _csv_decimal())


def _csv_float(text):
    return float(str(text).strip().replace(",", "."))


def _csv_delimiter_for_file(handle):
    first = handle.readline()
    handle.seek(0)
    return ";" if ";" in first else ","

# Slicer's "Reload" (slicer.util.reloadScriptedModule) re-executes this file, but a plain
# `import X` further down is a no-op once X is already in sys.modules - so without an explicit
# importlib.reload() here, edits to any Resources/*.py file can silently keep running the
# version from the FIRST time this module was ever loaded in the session, even after many
# reloads. Force a fresh read of our own submodules every time this file runs, leaf modules
# (measurement_logic, landmark_logic) before the modules that do `from ... import *` on them
# (measurements, landmarks), so the re-import below picks up the refreshed content.
import importlib
from DoggyboneLib import helpers
importlib.reload(helpers)
from DoggyboneLib import measurement_logic
importlib.reload(measurement_logic)
from DoggyboneLib import landmark_logic
importlib.reload(landmark_logic)
from DoggyboneLib import osteotomy_logic
from DoggyboneLib import guide_logic
importlib.reload(osteotomy_logic)
importlib.reload(guide_logic)
from DoggyboneLib import laterality
importlib.reload(laterality)
from DoggyboneLib import section_logic
importlib.reload(section_logic)
from DoggyboneLib import corrected_ct
importlib.reload(corrected_ct)
from DoggyboneLib import measurements
importlib.reload(measurements)
from DoggyboneLib import landmarks
importlib.reload(landmarks)
from DoggyboneLib import bone_config
importlib.reload(bone_config)
from DoggyboneLib import bones
importlib.reload(bones)
from DoggyboneLib import bone_export
importlib.reload(bone_export)
from DoggyboneLib import bone_split
importlib.reload(bone_split)

from DoggyboneLib.measurements import MEASUREMENTS
from DoggyboneLib.landmarks import LANDMARKS

# UI parts of DoggyboneWidget, one file per workflow step (see DoggyboneUI/). Reloaded like the
# DoggyboneLib modules above so Slicer's "Reload" picks up edits.
import DoggyboneUI.common
importlib.reload(DoggyboneUI.common)
from DoggyboneUI.common import *   # MODULE_PATH and the STATUS_* / *_VALUE_STYLE colours
importlib.reload(importlib.import_module('DoggyboneUI.ui_planes'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_correction'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_segmentation'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_guide_edit'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_guide_build'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_pins'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_limb_bar'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_combined'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_report'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_sulcus'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_trochlea'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_centering'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_condyle_circles'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_saw'))
importlib.reload(importlib.import_module('DoggyboneUI.ui_tibia'))
from DoggyboneUI.ui_planes import PlanesMixin
from DoggyboneUI.ui_correction import CorrectionMixin
from DoggyboneUI.ui_segmentation import SegmentationMixin
from DoggyboneUI.ui_guide_edit import GuideEditMixin
from DoggyboneUI.ui_guide_build import GuideBuildMixin
from DoggyboneUI.ui_pins import PinsMixin
from DoggyboneUI.ui_saw import SawMixin
from DoggyboneUI.ui_tibia import TibiaTargetsMixin
from DoggyboneUI.ui_limb_bar import LimbBarMixin
from DoggyboneUI.ui_centering import CenteringMixin
from DoggyboneUI.ui_condyle_circles import CondyleCirclesMixin
from DoggyboneUI.ui_combined import CombinedCorrectionMixin
from DoggyboneUI.ui_report import ReportMixin
from DoggyboneUI.ui_sulcus import SulcusPinMixin
from DoggyboneUI.ui_trochlea import TrochleaGuideMixin

#
# Doggybone
#


def _wrap_to_panel(*labels):
    """Word-wrapped labels follow the panel width. Without this a long text (e.g. a landmark hint)
    reports a wide size hint, and Slicer widens the whole module panel to fit it - the slice views
    are then pushed off screen. Also applies to labels on hidden pages of a stacked widget."""
    for label in labels:
        label.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)

class Doggybone(ScriptedLoadableModule):
  """Uses ScriptedLoadableModule base class, available at:
  https://github.com/Slicer/Slicer/blob/master/Base/Python/slicer/ScriptedLoadableModule.py
  """

  def __init__(self, parent):
    ScriptedLoadableModule.__init__(self, parent)
    self.parent.title = "DoggyBone3D"
    self.parent.categories = ["Orthopedics"]
    self.parent.dependencies = []
    self.parent.contributors = ["Matthias Frank (Kleintierklinik Frank & Partner, Freiburg)",
                                "Juliette Burg Personnaz, Andreas Voigt (CTK, LMU Munich; BoneAngleMeter)"]
    logoPath = os.path.join(os.path.dirname(__file__), "Resources", "Icons", "Doggybone_help_logo.png")
    logoHtml = (f'<p><img src="{qt.QUrl.fromLocalFile(logoPath).toString()}" width="120" height="120"></p>'
                if os.path.exists(logoPath) else "")
    self.parent.helpText = logoHtml + """
DoggyBone3D: landmark-based angle measurement of the canine hind limb, corrective osteotomy planning
(closing / opening wedge, bisecting principle, contact-congruent alignment, torsion) and
patient-specific cutting-guide design.
<p><b>For research use only - not a certified medical device.</b> All planning results must be
checked by the surgeon.</p>
"""
    self.parent.acknowledgementText = """
DoggyBone3D is developed by Matthias Frank, Kleintierklinik Frank &amp; Partner, Freiburg, Germany.
It is based on BoneAngleMeter by Juliette Burg Personnaz and Andreas Voigt, developed during
Juliette Burg Personnaz' doctorate at CTK, LMU Munich
(<a href="https://github.com/jburgp/BoneAngleMeter_public">github.com/jburgp/BoneAngleMeter_public</a>).
MIT License.
"""
    iconPath = os.path.join(os.path.dirname(__file__), "Resources", "Icons", "Doggybone.png")
    if os.path.exists(iconPath):
      self.parent.icon = qt.QIcon(iconPath)


class DoggyboneWidget(LimbBarMixin, CombinedCorrectionMixin, ReportMixin, TrochleaGuideMixin, SulcusPinMixin, CenteringMixin, CondyleCirclesMixin, TibiaTargetsMixin, PlanesMixin, CorrectionMixin, SegmentationMixin, GuideEditMixin, GuideBuildMixin, PinsMixin, SawMixin,
                      ScriptedLoadableModuleWidget):
    """
    Base widget that manages the measurement groups
    """

    SEGMENTATION_NODE_NAME = "Doggybone Bone Segmentation"

    # The bones of this limb that can be osteotomised, with everything the generic planning /
    # correction / guide code needs to know about each (DoggyboneLib/bones.py, bone_config.py).
    BONES = bones.BONES

    def _bone_config(self, name=None):
        """BoneConfig of the named bone (default: the bone selected for the osteotomy)."""
        if name is None:
            box = getattr(self, "osteotomy_bone", None)
            name = box.currentText if box is not None else ""
        try:
            return self.BONES.get(name)
        except KeyError:            # e.g. selector not filled yet
            return self.BONES.default

    # Per-bone lookups kept as dictionaries for the existing callers; filled from BONES.
    # Which measurement feeds the "suggest" button / prediction for each correction and bone.
    WEDGE_MEASUREMENT_NAME = property(lambda self: {b.name: b.wedge_measurement for b in self.BONES})
    # tibia: the torsion is corrected against the distal cochlea (tibial torsion) or the metatarsal axis
    ROTATION_MEASUREMENT_NAME = property(lambda self: {
        b.name: ("Tibial Metatarsal Angle" if b.name == "Tibia" and hasattr(self, "_tibia_torsion_key")
                 and self._tibia_torsion_key() == "tma" else b.rotation_measurement) for b in self.BONES})
    # Default target ("Zielwert") each measurement should read after correction, per bone. The
    # rotation targets are placeholders - they MUST be reviewed and set by the vet.
    WEDGE_TARGET_DEFAULT = property(lambda self: {b.name: b.wedge_target_default for b in self.BONES})
    ROTATION_TARGET_DEFAULT = property(lambda self: {b.name: b.rotation_target_default for b in self.BONES})
    # Landmark pair used as the medial->lateral reference direction at the osteotomy level.
    ML_LANDMARKS = property(lambda self: {b.name: b.ml_landmarks for b in self.BONES})

    # ---- the limb this widget plans (a module for another limb can subclass this widget and change these) ----
    LANDMARK_SET = LANDMARKS
    MEASUREMENT_SET = MEASUREMENTS
    FIDUCIAL_NODE_NAMES = {"Left": "DoggyboneFiducialsLeft", "Right": "DoggyboneFiducialsRight"}
    LIMB_LABEL = "hind limb"
    LATERALITY_SUPPORTED = True          # side check from the femur / tibia landmarks (laterality.py)

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        # macOS: after a layout switch (e.g. 3D view -> four-up) the window often keeps showing the old
        # picture until it loses focus - redraw everything once the new layout is in place
        layout_manager = slicer.app.layoutManager()
        if layout_manager is not None:
            layout_manager.layoutChanged.connect(self._on_layout_changed)

        # side and level (femur / tibia / overview) for the whole module
        self._build_limb_bar()

        #####################
        # GUI and connections
        #####################
        # Automatic Segmentation
        segmentation_collapsible_button = ctk.ctkCollapsibleButton()
        self._segmentation_collapsible = segmentation_collapsible_button     # the overview goes before it
        segmentation_collapsible_button.text = "3D Segmentation"
        # Its size hint must not set the module panel's width: the embedded segment editor asks for
        # ~520 px, Slicer then makes the panel ~580 px wide, and with the three slice views the main
        # window no longer fits a laptop screen (1512 pt). macOS / Qt 5 then stop redrawing the window
        # properly: module switches seem to need two clicks, menus and panels show old content.
        segmentation_collapsible_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        segmentation_collapsible_button.setStyleSheet(
            "ctkCollapsibleButton { background-color: #2b6cb0; color: white; font-weight: bold; }")
        self.layout.addWidget(segmentation_collapsible_button)
        segmentation_form_layout = qt.QFormLayout(segmentation_collapsible_button)
        segmentation_form_layout.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        self._place_limb_bar(segmentation_form_layout)          # side and level: first rows of the section
        # patient (kept in the scene); the number is printed on the guides and used in file names
        self.patient_name = qt.QLineEdit()
        self.patient_name.setPlaceholderText("name")
        self.patient_number = qt.QLineEdit()
        self.patient_number.setPlaceholderText("no.")
        self.patient_number.setToolTip("Patient number - printed on the guides together with bone, side "
                                       "and an arrow towards proximal, and used in the STL file names.")
        patient_row = qt.QHBoxLayout()
        patient_row.setContentsMargins(0, 0, 0, 0)
        patient_row.addWidget(self.patient_name, 3)
        patient_row.addWidget(qt.QLabel("No."))
        patient_row.addWidget(self.patient_number, 2)
        patient_widget = qt.QWidget()
        patient_widget.setLayout(patient_row)
        segmentation_form_layout.addRow("Patient", patient_widget)
        self._load_patient()
        self.patient_name.textChanged.connect(lambda _t: self._store_patient())
        self.patient_number.textChanged.connect(lambda _t: self._store_patient())
        self.apply_segmentation_button = qt.QPushButton("Apply")
        self.apply_segmentation_button.connect('clicked(bool)', self.onApplySegmentation)
        segmentation_form_layout.addRow("Segmentation", self.apply_segmentation_button)

        self.threshold_lower = qt.QSpinBox()
        self.threshold_lower.setRange(-3000, 3000)
        self.threshold_lower.setValue(300)
        self.threshold_lower.setMinimumWidth(70)
        self.threshold_upper = qt.QSpinBox()
        self.threshold_upper.setRange(-3000, 3000)
        self.threshold_upper.setValue(3000)
        self.threshold_upper.setMinimumWidth(70)
        segmentation_form_layout.addRow("Lower threshold", self.threshold_lower)
        segmentation_form_layout.addRow("Upper threshold", self.threshold_upper)

        # landmarks snap onto bone density at the segmentation's own Lower threshold
        landmark_logic.set_bone_threshold(self.threshold_lower.value)
        self.threshold_lower.valueChanged.connect(landmark_logic.set_bone_threshold)

        self.smoothing = qt.QDoubleSpinBox()
        self.smoothing.setRange(0, 1)
        self.smoothing.setDecimals(1)
        self.smoothing.setSingleStep(0.1)
        self.smoothing.setValue(0.5)
        segmentation_form_layout.addRow("Surface smoothing", self.smoothing)

        self.opacity_slider = qt.QSlider(qt.Qt.Horizontal)
        self.opacity_slider.setMinimum(0)
        self.opacity_slider.setMaximum(100)
        self.opacity_slider.setValue(70)
        self.opacity_slider.setToolTip(BONE_OPACITY_TIP)
        self.opacity_slider.valueChanged.connect(self._set_bone_opacity)
        segmentation_form_layout.addRow("Bone opacity", self.opacity_slider)

        self.segmentation_status = StatusLabel("no segmentation")
        self.segmentation_status.setWordWrap(True)
        # (the status row is added at the END of the section, below 'Export')

        # take over a segmentation made in the Segment Editor (only its VISIBLE segments)
        self.take_over_button = qt.QPushButton("Use Segment Editor segmentation")
        self.take_over_button.setToolTip(
            "Takes the segmentation you made in the Segment Editor as the Doggybone bone segmentation. "
            "Only the segments that are VISIBLE there (eye icon) are used and merged into one bone - "
            "hide a segment in the Segment Editor to leave it out. Replaces the current Doggybone "
            "segmentation (the editor's segmentation itself stays unchanged and is hidden).")
        self.take_over_button.clicked.connect(self.onTakeOverEditorSegmentation)
        segmentation_form_layout.addRow("From editor", self.take_over_button)

        # Clean-up of the bone segmentation with Segment Editor effects: a free-form lasso in the
        # 3D view keeps only the encircled region (through the full depth), then small islands
        # (noise, CT table fragments) are removed.
        self.erase_inside_button = qt.QPushButton("Erase inside")
        self.erase_inside_button.setCheckable(True)
        self.erase_inside_button.setToolTip(
            "Switch on, then draw around the part to REMOVE in the 3D view (hold the left mouse button): "
            "everything inside the lasso is removed through the full depth - rotate the view so that nothing "
            "you want to keep lies in front of or behind it. One stroke per click.")
        self.erase_inside_button.toggled.connect(self.onEraseInsideToggled)
        self.lasso_button = qt.QPushButton("Erase outside")
        self.lasso_button.setCheckable(True)
        self.lasso_button.setToolTip(
            "Switch on, then draw around the region to KEEP in the 3D view (hold the left mouse button): "
            "everything outside the lasso is removed through the full depth. One stroke per click.")
        self.lasso_button.toggled.connect(self.onLassoToggled)
        self.delete_cleanup_button = qt.QPushButton("Delete")
        self.delete_cleanup_button.setToolTip(
            "Delete all clean-up edits (erase inside / outside, islands, remove bone, fill cavities) - back to the "
            "segmentation as it was before the first clean-up step, to start again.")
        self.delete_cleanup_button.clicked.connect(self.onDeleteSegmentationEdits)
        lasso_row = qt.QHBoxLayout()
        lasso_row.setContentsMargins(0, 0, 0, 0)
        lasso_row.addWidget(self.lasso_button, 1)            # 'Erase outside' first
        lasso_row.addWidget(self.erase_inside_button, 1)
        lasso_row.addWidget(self.delete_cleanup_button, 1)
        lasso_row_widget = qt.QWidget()
        lasso_row_widget.setLayout(lasso_row)

        self.island_min_size = qt.QSpinBox()
        self.island_min_size.setRange(1, 100000000)
        self.island_min_size.setSingleStep(1000)
        self.island_min_size.setValue(1000)
        self.island_min_size.setSuffix(" voxels")
        self.island_min_size.setToolTip("Islands smaller than this are removed.")
        self.remove_islands_button = qt.QPushButton("Remove small islands")
        self.remove_islands_button.clicked.connect(self.onRemoveSmallIslands)
        islands_row = qt.QHBoxLayout()
        islands_row.setContentsMargins(0, 0, 0, 0)
        islands_row.addWidget(self.island_min_size)
        islands_row.addWidget(self.remove_islands_button, 1)
        self.fill_cavities_button = qt.QPushButton("Fill cavities")
        self.fill_cavities_button.setToolTip(
            "Make the bone SOLID: medullary canal, pores and cancellous gaps are filled (slice by slice "
            "across the bone and in 3D, small cortical gaps closed) - only the outer bone surface remains, "
            "so painting the guide footprint only reaches the outside. Neighbouring bones (patella, "
            "fabellae) stay separate. 'Delete' undoes it.")
        self.fill_cavities_button.clicked.connect(self.onFillCavities)
        islands_row.addWidget(self.fill_cavities_button, 1)
        self.remove_bone_button = qt.QPushButton("Remove bone (single click)")
        self.remove_bone_button.setCheckable(True)
        self.remove_bone_button.setToolTip(
            "Click a bone in the 3D view (patella, fabella, tibia ...) to delete it from the segmentation - "
            "the whole separate piece; thin partial-volume bridges to the femur are broken. Click the button "
            "again to stop. 'Delete' undoes all clean-up edits.")
        self.remove_bone_button.toggled.connect(self.onRemoveBoneToggled)
        islands_row_widget = qt.QWidget()
        islands_row_widget.setLayout(islands_row)
        # 'Clean-up', directly under it the islands tools (no label of their own), then 'Separate bones'
        segmentation_form_layout.addRow("Clean-up", lasso_row_widget)
        segmentation_form_layout.addRow("", islands_row_widget)
        segmentation_form_layout.addRow("", self.remove_bone_button)
        self.export_bone_button = qt.QPushButton("Export bone STL...")
        self.export_bone_button.setToolTip(
            "Save the segmented bone (as shown, after the clean-up) as a binary STL in mm - e.g. to print "
            "a bone model for test-fitting the guides. Coordinates as in the CT (not moved). With 'Femur' or "
            "'Tibia' chosen above only THAT bone is saved - separated from the other bones in the knee "
            "with its landmarks as seeds (needs the femur head / shaft resp. tibia shaft landmarks); on "
            "'Overview' the whole segmentation.")
        self.export_bone_button.clicked.connect(lambda: self.onExportBoneStl(self.segmentation_status))
        segmentation_form_layout.addRow("Export", self.export_bone_button)
        segmentation_form_layout.addRow("Status", self.segmentation_status)      # last row of the section

        # A VISIBLE, compact Segment Editor: interactive effects such as the Scissors/lasso only
        # receive the view's mouse events when their editor widget is part of the GUI. Only the
        # two clean-up effects are shown; its own undo/redo works together with the buttons above.
        editor = slicer.qMRMLSegmentEditorWidget()
        editor.setMRMLScene(slicer.mrmlScene)
        editor.setMaximumNumberOfUndoStates(3)
        for prop in ("segmentationNodeSelectorVisible", "sourceVolumeNodeSelectorVisible",
                     "switchToSegmentationsButtonVisible",
                     "unorderedEffectsVisible"):
            try:
                setattr(editor, prop, False)
            except Exception:
                logging.exception("Doggybone: non-critical step failed (continuing)")
        editor.setEffectNameOrder(["Scissors", "Islands"])
        editor_node = slicer.mrmlScene.GetFirstNodeByName("Doggybone segment editor")
        if editor_node is None:
            editor_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode", "Doggybone segment editor")
        editor.setMRMLSegmentEditorNode(editor_node)
        segmentation_form_layout.addRow(editor)
        editor.setVisible(False)   # used internally (Islands); the lasso is the module's own
        self._cleanup_editor_widget = editor
        if slicer.mrmlScene.GetFirstNodeByName(self.SEGMENTATION_NODE_NAME) is not None:
            status_text = self.segmentation_status.text
            self._ensure_cleanup_editor()
            self.segmentation_status.setText(status_text)

        # Measurements panel, embedded directly in this module's sidebar (always visible next to
        # the 3D/slice views) instead of a separate window - no switching between windows needed.
        # Wrapped in a collapsible section (like "3D Segmentation" above) so the whole thing can
        # be shown/hidden as one unit.
        measurements_collapsible_button = ctk.ctkCollapsibleButton()
        measurements_collapsible_button.text = "Measurements"
        # long landmark / measurement texts must wrap at the panel width, not widen the panel
        measurements_collapsible_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        measurements_collapsible_button.setStyleSheet(
            "ctkCollapsibleButton { background-color: #6b46c1; color: white; font-weight: bold; }")
        self.layout.addWidget(measurements_collapsible_button)
        self._measurements_collapsible = measurements_collapsible_button
        # landmarks are placed on the ORIGINAL bone only: opening the measurements shows the original dataset
        measurements_collapsible_button.connect(
            'contentsCollapsed(bool)', lambda collapsed: None if collapsed else self._on_measurements_opened())
        # landmarks can be set / moved ONLY while this section is open
        self._placement_gate = lambda: not measurements_collapsible_button.collapsed
        landmark_logic.set_placement_gate(self._placement_gate)       # set again in enter(): one gate per module
        measurements_collapsible_button.connect(
            'contentsCollapsed(bool)', lambda collapsed: self._sync_landmark_placement())
        measurements_layout = qt.QVBoxLayout(measurements_collapsible_button)

        self.side_selector = qt.QComboBox()
        self.side_selector.addItems(["Left", "Right"])
        self.side_selector.currentIndexChanged.connect(self._on_side_changed)

        # Reuse existing landmark lists (e.g. after "Reload") instead of adding a new pair each
        # time, and re-link landmarks that are already placed in them.
        self.left_panel = MeasurementsPanel('left',
            self._get_or_create_fiducial_node(self.FIDUCIAL_NODE_NAMES["Left"]), self,
            landmark_set=self.LANDMARK_SET, measurement_set=self.MEASUREMENT_SET)
        self.right_panel = MeasurementsPanel('right',
            self._get_or_create_fiducial_node(self.FIDUCIAL_NODE_NAMES["Right"]), self,
            landmark_set=self.LANDMARK_SET, measurement_set=self.MEASUREMENT_SET)
        self._relink_existing_landmarks(self.left_panel)
        self._relink_existing_landmarks(self.right_panel)
        # A closed scene (File > Close Scene) deletes the landmark lists - the panels would then
        # place plain "F-1, F-2 ..." points. After closing or loading a scene the module is rebuilt,
        # which creates / re-links the landmark lists.
        self._scene_observers = [
            slicer.mrmlScene.AddObserver(slicer.mrmlScene.EndCloseEvent, self._on_scene_reset),
            slicer.mrmlScene.AddObserver(slicer.mrmlScene.EndImportEvent, self._on_scene_reset)]
        # the shown current values / calculated corrections follow the landmarks: refresh (debounced)
        # whenever a landmark is placed, moved or deleted - and once after the module is (re)loaded
        self._landmark_observers = []
        self._ensure_landmark_observers()

        self.side_stack = qt.QStackedWidget()
        self.side_stack.addWidget(self.left_panel)
        self.side_stack.addWidget(self.right_panel)

        side_row = qt.QHBoxLayout()
        self._measurement_side_label = qt.QLabel("Side")
        side_row.addWidget(self._measurement_side_label)
        side_row.addWidget(self.side_selector)
        side_row.addSpacing(16)
        side_row.addWidget(qt.QLabel("Bone opacity"))
        self.measurement_opacity_slider = self._new_bone_opacity_slider()
        side_row.addWidget(self.measurement_opacity_slider, 1)
        side_row_widget = qt.QWidget()
        side_row_widget.setLayout(side_row)

        measurements_layout.addWidget(side_row_widget)

        # side check: the landmarks themselves tell which limb they belong to (handedness of the
        # anatomical frame, see DoggyboneLib/laterality.py) - shown live, with a one-click fix when
        # they sit in the wrong list
        laterality_row = qt.QHBoxLayout()
        laterality_row.setContentsMargins(0, 0, 0, 0)
        laterality_row.addWidget(qt.QLabel("Status"))
        self.laterality_label = StatusLabel("Place the landmarks of the selected side.")
        self.laterality_label.setWordWrap(True)
        laterality_row.addWidget(self.laterality_label, 1)
        self.laterality_move_button = qt.QPushButton("Move")
        self.laterality_move_button.setVisible(False)
        self.laterality_move_button.clicked.connect(lambda _checked=False: self.onLateralityMove())
        laterality_row.addWidget(self.laterality_move_button)
        laterality_row_widget = qt.QWidget()
        laterality_row_widget.setLayout(laterality_row)
        # (the status row is added at the END of the section, below the landmark panels - see below)
        # shaft-axis points centred in the bone cross-section (limbs that define such pairs)
        self._build_centering(measurements_layout)
        self._build_condyle_circles(measurements_layout)

        # slice views aligned to the BONE instead of the scanner (the limb is never lying exactly
        # along the scanner axes): red = perpendicular to the shaft axis, green = frontal plane
        # (shaft + condylar axis), yellow = sagittal plane
        align_row = qt.QHBoxLayout()
        align_row.addWidget(qt.QLabel("Slice views"))
        self.view_align_selector = qt.QComboBox()
        self.view_align_selector.addItems(["Scanner"] + [f"Aligned to {name.lower()}" for name in self.BONES.names])
        self.view_align_selector.setToolTip(
            "Scanner: the usual axial / coronal / sagittal views of the CT.\n"
            "Aligned: red = perpendicular to the shaft axis, green = frontal plane (shaft axis + "
            "caudal condylar axis), yellow = sagittal plane - independent of how the limb lay in "
            "the scanner. Needs the two shaft midpoints (and the condyle points for the rotation).")
        self.view_align_selector.currentIndexChanged.connect(lambda _i: self.onAlignSliceViews())
        align_row.addWidget(self.view_align_selector, 1)
        self.view_align_update = qt.QPushButton("Update")
        self.view_align_update.setToolTip("Re-align after landmarks were moved, centred on the crosshair.")
        self.view_align_update.clicked.connect(self.onAlignSliceViews)
        align_row.addWidget(self.view_align_update)
        align_row_widget = qt.QWidget()
        align_row_widget.setLayout(align_row)
        measurements_layout.addWidget(align_row_widget)
        measurements_layout.addWidget(self.side_stack, 1)
        measurements_layout.addWidget(laterality_row_widget)                 # status: last row of the section

        # Osteotomy planning (stage 1): a cutting plane, parametrically seeded from the existing
        # bone shaft axis (reusing the same landmarks already placed for the angle measurements),
        # then handed off to Slicer's native, fully-interactive plane widget for fine adjustment.
        osteotomy_collapsible_button = ctk.ctkCollapsibleButton()
        self._osteotomy_collapsible = osteotomy_collapsible_button
        # opening the osteotomy panel (e.g. coming back from the guide tools): original / preview / compare
        # views as the osteotomy planning shows them
        osteotomy_collapsible_button.connect('contentsCollapsed(bool)',
                                             lambda collapsed: None if collapsed else self._on_planning_section_opened(
                                                 self._on_osteotomy_panel_opened))
        # the two 3D views original | corrected only while the osteotomy planning is open
        osteotomy_collapsible_button.connect('contentsCollapsed(bool)',
                                             lambda collapsed: self._sync_compare_with_osteotomy())
        osteotomy_collapsible_button.text = "Osteotomy Planning"
        # rows keep their gaps: the section is never squeezed below its content
        self._osteotomy_fitter = SectionFitter(osteotomy_collapsible_button)
        osteotomy_collapsible_button.setStyleSheet(
            "ctkCollapsibleButton { background-color: #c05621; color: white; font-weight: bold; }")
        osteotomy_collapsible_button.collapsed = True
        # Without this, expanding this section (by far the largest/most widget-dense one) makes
        # its content's natural, unconstrained width propagate up to the whole module panel -
        # the panel then jumps to that width and the divider between the panel and the 3D view
        # can no longer be dragged narrower. Telling the collapsible button to IGNORE its
        # content's size hint for the purposes of its own minimum size lets the panel keep
        # whatever width was dragged, with the content wrapping/scrolling inside as needed,
        # exactly like the smaller Segmentation/Measurements sections already do.
        osteotomy_collapsible_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        self.layout.addWidget(osteotomy_collapsible_button)
        osteotomy_form_layout = qt.QFormLayout(osteotomy_collapsible_button)
        osteotomy_form_layout.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)

        self.osteotomy_side = qt.QComboBox()
        self.osteotomy_side.addItems(["Left", "Right"])
        self.osteotomy_side.currentIndexChanged.connect(self._update_plane_handle_interactivity)
        # the other side's landmarks -> its current values / calculated corrections
        self.osteotomy_side.currentIndexChanged.connect(
            lambda _i: (self._ensure_landmark_observers(), self._schedule_values_refresh()))
        # the measurement panel shows the side that is planned (its landmarks feed the corrections)
        self.osteotomy_side.currentIndexChanged.connect(self._sync_measurement_side)
        self.osteotomy_side.currentIndexChanged.connect(lambda _i: self._apply_bone_view())
        osteotomy_form_layout.addRow("Side", self.osteotomy_side)

        self.osteotomy_bone = qt.QComboBox()
        self.osteotomy_bone.addItems(self.BONES.names)
        self.osteotomy_bone.currentIndexChanged.connect(self._on_osteotomy_bone_changed)
        osteotomy_form_layout.addRow("Bone", self.osteotomy_bone)

        self.osteotomy_technique = qt.QComboBox()
        self.osteotomy_technique.addItems(["OWO - Opening Wedge", "CWO - Closing Wedge"])
        self.osteotomy_technique.setCurrentText("CWO - Closing Wedge")          # default at start
        self.osteotomy_technique.setToolTip(
            "OWO: one cut is enough, the distal fragment is opened up, the gap stays/is bridged "
            "(e.g. plate/bone graft). CWO: a bone wedge is removed, no gap - needs a second, "
            "converging cutting plane.")
        osteotomy_form_layout.addRow("Technique", self.osteotomy_technique)
        self.osteotomy_technique.currentIndexChanged.connect(lambda _i: self._on_technique_changed())

        self.reference_plane_selector = qt.QComboBox()
        self.reference_plane_selector.addItems(["Proximal", "Distal"])
        self.reference_plane_selector.currentIndexChanged.connect(self._on_master_plane_changed)
        osteotomy_form_layout.addRow("Master cutting plane", self.reference_plane_selector)

        # (kept for the status text it receives, not shown in the panel)
        self.actual_plane_angle_label = qt.QLabel("Master/SECOND angle: --")

        # Compact target-anatomy workflow: measured anatomy first, then postoperative targets.
        osteotomy_form_layout.addRow(qt.QLabel("<b>Measured values</b>"))
        self.current_values_label = qt.QLabel("Place the required landmarks")
        self.current_values_label.setWordWrap(True)
        osteotomy_form_layout.addRow(self.current_values_label)

        osteotomy_form_layout.addRow(qt.QLabel("<b>Target values</b>"))
        self.target_wedge_value = qt.QDoubleSpinBox()
        self.target_wedge_value.setRange(-90.0, 180.0)
        self.target_wedge_value.setSingleStep(0.5)
        self.target_wedge_value.setSuffix(" °")
        osteotomy_form_layout.addRow("Varus/valgus target", self.target_wedge_value)

        self.target_rotation_value = qt.QDoubleSpinBox()
        self.target_rotation_value.setRange(-90.0, 90.0)
        self.target_rotation_value.setSingleStep(0.5)
        self.target_rotation_value.setSuffix(" °")
        osteotomy_form_layout.addRow("Torsion target", self.target_rotation_value)
        # femur: a sagittal correction entered by hand (no measurement behind it)
        self.femur_sagittal_value = qt.QDoubleSpinBox()
        self.femur_sagittal_value.setRange(-45.0, 45.0)
        self.femur_sagittal_value.setSingleStep(0.5)
        self.femur_sagittal_value.setSuffix(" \N{DEGREE SIGN}")
        self.femur_sagittal_value.setValue(0.0)
        self.femur_sagittal_value.setToolTip(
            "Manual sagittal correction of the femur (no measurement needed), about the medio-lateral axis "
            "at the cut. + corrects a PROCURVATUM (the far end of the moving fragment goes cranially), "
            "- corrects a RECURVATUM. Combined with the varus/valgus and torsion correction; the frontal and "
            "torsion values are re-solved so their targets are still met.")
        osteotomy_form_layout.addRow("Sagittal (manual)", self.femur_sagittal_value)
        self._osteotomy_form_layout = osteotomy_form_layout
        sagittal_field = self._build_tibia_targets(osteotomy_form_layout)   # tibia: table of current / target values

        osteotomy_form_layout.addRow(qt.QLabel("<b>Calculated correction</b>"))
        self.calculated_wedge = qt.QDoubleSpinBox()
        self.calculated_wedge.setRange(-180.0, 180.0)
        self.calculated_wedge.setSuffix(" °")
        self.calculated_wedge.setReadOnly(True)
        self.calculated_wedge.setButtonSymbols(qt.QAbstractSpinBox.NoButtons)
        osteotomy_form_layout.addRow("Varus/valgus", self.calculated_wedge)

        self.rotation_angle = qt.QDoubleSpinBox()
        self.rotation_angle.setRange(-90.0, 90.0)
        self.rotation_angle.setSingleStep(0.5)
        self.rotation_angle.setSuffix(" °")
        self.rotation_angle.setReadOnly(True)
        self.rotation_angle.setButtonSymbols(qt.QAbstractSpinBox.NoButtons)
        osteotomy_form_layout.addRow("Torsion", self.rotation_angle)
        osteotomy_form_layout.addRow("Sagittal (TPA)", sagittal_field)

        self.target_wedge_value.valueChanged.connect(self._on_target_values_changed)
        self._register_lib_providers()
        # only USER edits reach this (the code sets the field with blocked signals); connected first,
        # so the refresh below no longer re-seeds the target from the current value
        self.target_rotation_value.valueChanged.connect(self._on_rotation_target_edited)
        self.target_rotation_value.valueChanged.connect(self._on_target_values_changed)
        self.femur_sagittal_value.valueChanged.connect(self._on_target_values_changed)
        self._on_osteotomy_bone_changed(self.osteotomy_bone.currentIndex)


        # CWO is always contact-congruent (hinge closure + torsion about the contact normal); the
        # former measurement-based alternative was removed.

        self.osteotomy_insert_button = qt.QPushButton("Insert/update MASTER plane")
        self.osteotomy_insert_button.clicked.connect(self.onInsertMasterPlane)
        osteotomy_form_layout.addRow(self.osteotomy_insert_button)

        # The MASTER plane is aligned by the bisecting principle automatically when it is created
        # (onInsertMasterPlane); afterwards it can be moved/rotated by hand.

        self.insert_distal_plane_button = qt.QPushButton("Create/update SECOND plane from MASTER")
        self.insert_distal_plane_button.clicked.connect(self.onCreateDerivedPlane)
        osteotomy_form_layout.addRow(self.insert_distal_plane_button)

        # ONE visible status line for the whole osteotomy section (planes and correction preview);
        # both names point to it (older code writes to either)
        self.correction_status = StatusLabel("Osteotomy: start with 'Insert/update MASTER plane'.")
        self.correction_status.setWordWrap(True)
        self.correction_status.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        self.osteotomy_status = self.correction_status

        #############################
        # Corrective osteotomy (wedge + rotation, with live preview)
        #############################

        osteotomy_form_layout.addRow(qt.QLabel("<b>Preview</b>"))

        self.reduction_gap = qt.QDoubleSpinBox()
        self.reduction_gap.setRange(0.0, 0.5)
        self.reduction_gap.setDecimals(2)
        self.reduction_gap.setSingleStep(0.05)
        self.reduction_gap.setValue(0.0)                 # default: fragments reduced without a gap
        self.reduction_gap.setSuffix(" mm")
        self.reduction_gap.setToolTip(
            "Small gap left between the cut faces after reduction (0.1-0.3 mm recommended) to avoid "
            "tension. The moved fragment is shifted along the cut normal; the reduction-guide pins "
            "follow, i.e. they sit this much farther apart than in the cutting guide. "
            "Applied with the next preview update.")
        osteotomy_form_layout.addRow("Reduction gap", self.reduction_gap)

        self.preview_button = qt.QPushButton("Show/update correction preview")
        self.preview_button.setToolTip(
            "Splits the segmented bone model at the cutting plane(s) and shows the moving "
            "fragment shifted according to the wedge + rotation correction (the other fragment "
            "stays fixed).")
        self.preview_button.clicked.connect(self.onPreviewCorrection)

        # Clinical fine adjustment AFTER the calculated angular correction.  These are
        # translations in the LOCAL X/Y axes of the MASTER cutting plane only.  They do not
        # change varus/valgus, torsion, or the plane-normal (contact) position.
        self.fragment_shift_x = qt.QDoubleSpinBox()
        self.fragment_shift_x.setRange(-20.0, 20.0)
        self.fragment_shift_x.setDecimals(1)
        self.fragment_shift_x.setSingleStep(0.5)
        self.fragment_shift_x.setSuffix(" mm")
        self.fragment_shift_x.setToolTip("Fine translation of the corrected fragment along local X of the MASTER cutting plane.")
        # (not shown in the panel - holds the X/Y gizmo's shift)

        self.fragment_shift_y = qt.QDoubleSpinBox()
        self.fragment_shift_y.setRange(-20.0, 20.0)
        self.fragment_shift_y.setDecimals(1)
        self.fragment_shift_y.setSingleStep(0.5)
        self.fragment_shift_y.setSuffix(" mm")
        self.fragment_shift_y.setToolTip("Fine translation of the corrected fragment along local Y of the MASTER cutting plane.")
        # (not shown in the panel - holds the X/Y gizmo's shift)

        # (reset button not shown in the panel)
        self.fragment_shift_x.valueChanged.connect(self._on_fragment_shift_changed)
        self.fragment_shift_y.valueChanged.connect(self._on_fragment_shift_changed)

        self.clear_preview_button = qt.QPushButton("Remove preview")
        self.clear_preview_button.clicked.connect(self.onClearPreview)

        self.reset_planning_button = qt.QPushButton("Reset planning (re-read landmarks)")
        self.reset_planning_button.setToolTip(
            "Back to zero for the selected side and bone: removes the preview, the X/Y gizmo and "
            "both cutting planes, sets fragment shift and direct correction values to 0, and "
            "re-reads the measured values and calculated corrections from the CURRENT landmarks "
            "(so corrected landmarks are taken over). Target values are kept.")
        self.reset_planning_button.clicked.connect(self.onResetOsteotomyPlanning)

        self.save_screenshot_button = qt.QPushButton("Save screenshot of 3D view...")
        self.save_screenshot_button.setToolTip(
            "Saves the current 3D view as a PNG image - e.g. to document the preview of the "
            "final result. Zoom/rotate the 3D view as desired first.")
        self.save_screenshot_button.clicked.connect(self.onSaveScreenshot)
        # the four preview buttons in two rows (saves space)
        self.preview_button.setText("Show/update preview")
        self.reset_planning_button.setText("Reset planning")
        self.save_screenshot_button.setText("Save 3D screenshot...")
        preview_grid = qt.QGridLayout()
        preview_grid.setContentsMargins(0, 0, 0, 0)
        preview_grid.setHorizontalSpacing(4)
        preview_grid.setVerticalSpacing(2)
        preview_grid.addWidget(self.preview_button, 0, 0)
        preview_grid.addWidget(self.clear_preview_button, 0, 1)
        preview_grid.addWidget(self.reset_planning_button, 1, 0)
        preview_grid.addWidget(self.save_screenshot_button, 1, 1)
        self.export_corrected_ct_button = qt.QPushButton("Export corrected CT (DICOM)...")
        self.export_corrected_ct_button.setToolTip(
            "SIMULATED CT of the planned correction as a NEW DICOM series of the same patient / study: the "
            "moving fragment (bone inside its surface) is cut out of a copy of the CT and pasted where the "
            "preview puts it (incl. fine shift), its old place filled with soft tissue. Soft tissue and the "
            "fibula do not move. Series description 'PLANUNG SIMULIERT ... NICHT DIAGNOSTISCH'. "
            "Written to a folder - not sent to a PACS. Needs the preview.")
        self.export_corrected_ct_button.clicked.connect(self.onExportCorrectedCt)
        preview_grid.addWidget(self.export_corrected_ct_button, 2, 0, 1, 2)
        self.reset_all_button = qt.QPushButton("Reset planning and guides")
        self.reset_all_button.setToolTip(
            "Start the osteotomy over: removes the preview, both cutting planes AND everything of the saw "
            "guide and the reduction guide (footprints, guide bodies, pins, sleeves, saw boxes, labels). "
            "Landmarks, measurements, segmentation and target values are kept. Asks before deleting.")
        self.reset_all_button.setStyleSheet("QPushButton { color: #9b1c1c; }")
        self.reset_all_button.clicked.connect(self.onResetPlanningAndGuides)
        preview_grid.addWidget(self.reset_all_button, 3, 0, 1, 2)
        preview_widget = qt.QWidget()
        preview_widget.setLayout(preview_grid)
        osteotomy_form_layout.addRow(preview_widget)


        # With an active preview (always, no options): the original segmentation is hidden in 3D,
        # the landmarks / spheres / axes are shown in the corrected position and the cutting planes
        # are hidden - everything comes back with 'Remove preview'. The landmark names: checkbox.
        self.show_landmark_labels = qt.QCheckBox("Show all landmark descriptions")
        self.show_landmark_labels.setChecked(False)
        self.show_landmark_labels.setToolTip(
            "Show the names of all landmarks in the 3D and slice views - original and corrected position, "
            "left and right (while measuring the names are always shown).")
        self.show_landmark_labels.toggled.connect(lambda _c: self._apply_landmark_label_visibility())
        self.show_cutting_planes = qt.QCheckBox("Show cutting planes")
        self.show_cutting_planes.setChecked(True)
        self.show_cutting_planes.setToolTip(
            "Show / hide the cutting planes and their L / M markers. Unticked automatically while the "
            "correction preview is shown; 'Remove preview' sets it back.")
        self.show_cutting_planes.toggled.connect(lambda _c: self._apply_cutting_plane_visibility())
        view_row = qt.QHBoxLayout()
        view_row.setContentsMargins(0, 0, 0, 0)
        view_row.addWidget(self.show_landmark_labels)
        view_row.addWidget(self.show_cutting_planes)
        view_row.addStretch(1)
        self.compare_views_checkbox = qt.QCheckBox("Show original/corrected 3D views")
        self.compare_views_checkbox.setChecked(False)
        self.compare_views_checkbox.setToolTip(
            "Two 3D views side by side: the CORRECTED bone (correction preview) with the corrected landmarks and "
            "axes, and the ORIGINAL bone with its landmarks, axes and cutting planes. Both views turn and zoom "
            "together. Untick to return to the previous layout.")
        self.compare_views_checkbox.toggled.connect(self.onCompareViewsToggled)
        view_widget = qt.QWidget()
        view_widget.setLayout(view_row)
        osteotomy_form_layout.addRow(view_widget)
        osteotomy_form_layout.addRow(self.compare_views_checkbox)

        self.segment_opacity_slider = self._new_bone_opacity_slider()
        osteotomy_form_layout.addRow("Bone opacity", self.segment_opacity_slider)
        osteotomy_form_layout.addRow("Status", self.correction_status)

        # Guide planning (stage 2, upcoming): placeholder section so the entry point is already
        # visible once the guide geometry (cutting slot + drill sleeves, STL export) is built on
        # top of the plane(s)/correction above.
        guide_collapsible_button = ctk.ctkCollapsibleButton()
        guide_collapsible_button.text = "Guide Planning"
        guide_collapsible_button.setStyleSheet(
            "ctkCollapsibleButton { background-color: #718096; color: white; font-weight: bold; }")
        guide_collapsible_button.collapsed = True
        self._guide_collapsible = guide_collapsible_button
        guide_collapsible_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        self.layout.addWidget(guide_collapsible_button)
        self._guide_collapsible = guide_collapsible_button
        # MaMaMia pin (saw guide): shown only while the guide panel is open
        guide_collapsible_button.connect('contentsCollapsed(bool)',
                                         lambda _c: self._sync_sulcus_visibility()
                                         if hasattr(self, "_sync_sulcus_visibility") and hasattr(self, "guide_gap") else None)
        # opening / closing the guide panel switches the uncut bone on / off in 3D (saw guide vs. preview)
        guide_collapsible_button.connect('contentsCollapsed(bool)', lambda collapsed: (
            None if collapsed or getattr(self, "_pin_picker", None) is not None else self._install_pin_picker(),
            None if collapsed else self._on_planning_section_opened(self._show_osteotomy_view),
            self._sync_original_segmentation()))
        # landmarks, measurement axes / spheres / CORA planes, cross-sections and the osteotomy planes
        # are not shown while the guides are worked on (restored when the guide panel is closed)
        guide_collapsible_button.connect('contentsCollapsed(bool)', lambda collapsed: (
            self._hide_overlays_for_guides(False) if collapsed else self._schedule_hide_overlays_for_guides(),
            None if collapsed else self._sync_shortening_boxes_from_scene()))
        guide_layout = qt.QVBoxLayout(guide_collapsible_button)
        guide_info_label = qt.QLabel(
            "Footprint = coloured area on the bone surface where the guide sits. Paint it by hand "
            "with Brush + anywhere on the outer bone surface around the osteotomy (rotate "
            "the view as needed), then extrude it into the guide body.")
        guide_info_label.setWordWrap(True)
        guide_layout.addWidget(guide_info_label)
        self._guide_info_label = guide_info_label           # text follows the guide mode
        guide_info_label.setVisible(False)                   # no description shown (kept for the mode text)

        guide_form = qt.QFormLayout()
        guide_form.setHorizontalSpacing(6)
        guide_layout.addLayout(guide_form)
        # bone opacity at the TOP of the guide panel: lower it to inspect the guide on the bone at once
        self.guide_opacity_slider = self._new_bone_opacity_slider()
        guide_form.addRow("Bone opacity", self.guide_opacity_slider)
        self.guide_mode_saw = qt.QRadioButton("2. Saw guide")
        self.guide_mode_reduction = qt.QRadioButton("1. Reduction guide")
        self.guide_mode_saw.setToolTip("Cutting guide on the bone as it is (saw slots, pin sleeves).")
        self.guide_mode_reduction.setToolTip(
            "Guide painted on the fragments in the CORRECTED position; sleeves over the pins of the saw "
            "guide hold the reduction. Keep it small to leave room for the plate.")
        # workflow order: pins after the reduction -> reduction guide first, then the saw guide
        self.guide_mode_reduction.setChecked(True)
        self._guide_mode = "reduction"
        self._guide_mode_group = qt.QButtonGroup()
        self.guide_mode_trochlea = qt.QRadioButton("3. Trochlea")
        self.guide_mode_trochlea.setToolTip(
            "Femur only, WITHOUT an osteotomy: guide on the bone as it is for a trochlear prosthesis - the saw "
            "slot of the PGR resection or the guide pin of the MaMaMia prosthesis. "
            "Needs only the femur landmarks of the anatomical frame, no correction planning.")
        self._guide_mode_group.addButton(self.guide_mode_saw)
        self._guide_mode_group.addButton(self.guide_mode_reduction)
        self._guide_mode_group.addButton(self.guide_mode_trochlea)
        for mode_button in (self.guide_mode_reduction, self.guide_mode_saw, self.guide_mode_trochlea):
            mode_button.toggled.connect(lambda checked: self.onGuideModeChanged() if checked else None)
        mode_row = qt.QHBoxLayout()
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.addWidget(self.guide_mode_reduction)
        mode_row.addWidget(self.guide_mode_saw)
        mode_row.addWidget(self.guide_mode_trochlea)
        mode_widget = qt.QWidget()
        mode_widget.setLayout(mode_row)
        guide_form.addRow("Guide", mode_widget)
        self.reduction_type = qt.QComboBox()
        self.reduction_type.addItems(["Pin bar (seated on the bone)", "Bone-contact footprint"])
        self.reduction_type.setToolTip(
            "Bar: a rod with a boss around every pin holds the pins in the corrected position - no "
            "footprint, the bone stays free for the plate. Footprint: painted guide on the corrected bone.")
        self.reduction_standoff = qt.QDoubleSpinBox()
        self.reduction_standoff.setRange(3.0, 60.0)
        self.reduction_standoff.setValue(15.0)
        self.reduction_standoff.setSuffix(" mm")
        self.reduction_standoff.setToolTip("Height of the bar's underside region above the highest pin entry.")
        self.reduction_bar_diameter = qt.QDoubleSpinBox()
        self.reduction_bar_diameter.setRange(3.0, 15.0)
        self.reduction_bar_diameter.setValue(6.0)
        self.reduction_bar_diameter.setSuffix(" mm")
        self.reduction_bar_diameter.setToolTip("Diameter of the connecting rod.")
        self.reduction_boss_height = qt.QDoubleSpinBox()
        self.reduction_boss_height.setRange(4.0, 25.0)
        self.reduction_boss_height.setValue(10.0)
        self.reduction_boss_height.setSuffix(" mm")
        self.reduction_boss_height.setToolTip("Length of the guiding boss around each pin (longer = less play).")
        reduction_grid = qt.QGridLayout()
        reduction_grid.setContentsMargins(0, 0, 0, 0)
        reduction_grid.setHorizontalSpacing(6)
        # the reduction guide is always the pin bar (no painted bone-contact footprint): Type not shown
        self.reduction_type.setCurrentIndex(0)
        self.reduction_type.setVisible(False)
        self.reduction_standoff.setToolTip("Top of the guide above the highest pin entry.")
        self.reduction_bar_diameter.setToolTip("Width of the webs joining the pin bosses.")
        for col, (label, field) in enumerate((("Height", self.reduction_standoff),
                                              ("Width", self.reduction_bar_diameter))):
            field.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            field.setMinimumWidth(55)
        def row_spin(lo, hi, step, suffix, tip, decimals=1, special=None):
            box = qt.QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setSingleStep(step)
            box.setDecimals(decimals)
            box.setSuffix(suffix)
            box.setToolTip(tip)
            if special:
                box.setSpecialValueText(special)
            box.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            box.setMinimumWidth(55)
            return box
        self.pin_row_count = qt.QSpinBox()
        self.pin_row_count.setRange(1, 4)
        self.pin_row_count.setValue(2)
        self.pin_row_count.setToolTip("Number of pins per fragment.")
        # one spacing per fragment: cut -> first pin = pin -> pin (the same step), so the saw guide can be
        # moved one hole along the pins (shortening) and still meets the reduction guide's pins
        spacing_tip = ("{0} fragment: distance cut -> first pin AND pin -> pin (one step). auto: from the pin "
                       "diameter (sleeve + 2 mm, at least 3 x pin). If the step is below the saw guide's minimum "
                       "distance from the cut, it is raised in 0.5 mm steps until it is above it.")
        self.pin_row_spacing_proximal = row_spin(0.0, 30.0, 0.5, " mm", spacing_tip.format("Proximal"), special="auto")
        self.pin_row_spacing_distal = row_spin(0.0, 30.0, 0.5, " mm", spacing_tip.format("Distal"), special="auto")
        self.place_pin_rows_button = qt.QPushButton("Place pins")
        self.place_pin_rows_button.setToolTip(
            "One row of centred, parallel pins per fragment (parallel to the cut plane(s)). Drag the "
            "row handles along the bone to adjust. With 'Pins': click the bone to add a pin, click a pin "
            "to select it and move it with the small gizmo, click the selected pin again to remove it. "
            "Added or moved pins are kept when the rows are recalculated.")
        self.place_pin_rows_button.clicked.connect(self.onPlacePinRows)
        self.pin_centre_checkbox = qt.QCheckBox("Centre in bone")
        self.pin_centre_checkbox.setChecked(False)
        self.pin_centre_checkbox.setToolTip(
            "Off (default): a pin set by hand or moved with the gizmo goes exactly where you put it. "
            "On: it is snapped to the centre of the bone cross-section (the gizmo then only chooses its "
            "level along the bone). The automatic pin rows are always centred. All pins always stay "
            "parallel to each other and to the cut plane(s).")
        self.pin_centre_checkbox.setVisible(False)   # not offered: manual pins go exactly where they are put
        self.reduction_delete_pins_button = qt.QPushButton("Delete pins")
        self.reduction_delete_pins_button.setToolTip("Delete all pins (and the reduction guide built on them).")
        self.reduction_delete_pins_button.clicked.connect(self.onDeletePins)
        self.reduction_ring_checkbox = qt.QCheckBox("Ring frame")
        self.reduction_ring_checkbox.setChecked(True)
        self.reduction_ring_checkbox.setToolTip(
            "The webs run as a closed ring along the outline of all pins (plus links to inner pins) instead "
            "of a single chain - two bridges across the osteotomy, much stiffer against rotation and "
            "bending. Needs pins that do not all lie in one line.")
        self.pin_row_pattern = qt.QComboBox()
        self.pin_row_pattern.addItems(["Row", "Staggered", "Manual"])
        self.pin_row_pattern.setCurrentIndex(0)                 # default: 'Row'
        self.pin_row_pattern.setToolTip(
            "Pin distribution: 'Row' - automatic, all pins on the bone centre line; 'Staggered' - automatic, "
            "pins alternately offset to both sides of the centre (as far as the bone allows, max. 4 mm) - more "
            "stable and gives a wider ring; 'Manual' - click every pin on the corrected bone yourself.")
        self.pin_row_pattern.currentIndexChanged.connect(lambda _i: self._pin_distribution_changed())
        self.reduction_filled_checkbox = qt.QCheckBox("Filled frame")
        self.reduction_filled_checkbox.setChecked(False)
        self.reduction_filled_checkbox.setToolTip(
            "The whole area inside the ring becomes solid - stiffer, but it covers more bone (less room for "
            "the plate).")
        self.reduction_filled_checkbox.setVisible(False)    # not offered (open ring only)
        self.reduction_contact_only_checkbox = qt.QCheckBox("Contact only at pins")
        self.reduction_contact_only_checkbox.setChecked(True)
        self.reduction_contact_only_checkbox.setToolTip(
            "The guide touches the bone only with the small cylinders around the pins; the webs / ring / "
            "frame follow the bone surface 'Clearance' mm above it - stiff and low.")
        self.reduction_clearance = qt.QDoubleSpinBox()
        self.reduction_clearance.setRange(1.0, 30.0)
        self.reduction_clearance.setSingleStep(0.5)
        self.reduction_clearance.setValue(3.0)
        self.reduction_clearance.setSuffix(" mm")
        self.reduction_clearance.setToolTip("Free space between the bone and the underside of the webs / frame.")
        self.reduction_clearance.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.reduction_clearance.setMinimumWidth(55)
        self.reduction_contact_only_checkbox.toggled.connect(self.reduction_clearance.setEnabled)
        self.pin_tilt = row_spin(-60.0, 60.0, 5.0, "\N{DEGREE SIGN}",
                                 "Turns all pins WITHIN the cutting plane (about the cut normal) - for a better "
                                 "approach to the bone. The pins stay parallel to the cut (they can never meet the "
                                 "saw blade) and parallel to each other. + = pin heads towards proximal.", decimals=0)
        self.pin_tilt.setValue(0.0)
        # layout: label | field | label | field - pairs of related values, then the two options, then
        # the pin buttons (the guide parameters below use the same label width, so all fields line up)
        self._reduction_labels = []

        def red_label(text):
            label = qt.QLabel(text)
            self._reduction_labels.append(label)
            return label
        self._reduction_diam_label = red_label("Pin size")    # pin diameter field placed next to it in reduction mode
        for row, (l1, f1, l2, f2) in enumerate((
                ("Height", self.reduction_standoff, "Width", self.reduction_bar_diameter),
                ("Pins", self.pin_row_count, "Pattern", self.pin_row_pattern),
                ("Spacing P", self.pin_row_spacing_proximal, "Spacing D", self.pin_row_spacing_distal),
                (None, None, "Pin tilt", self.pin_tilt),
                ("Red. gap", None, "Clearance", self.reduction_clearance))):
            if l1 is not None:
                reduction_grid.addWidget(red_label(l1), row, 0)
                if f1 is not None:
                    reduction_grid.addWidget(f1, row, 1)
            else:
                reduction_grid.addWidget(self._reduction_diam_label, row, 0)
            reduction_grid.addWidget(red_label(l2), row, 2)
            reduction_grid.addWidget(f2, row, 3)
        # the osteotomy panel's 'Reduction gap' once more here (same value, both fields linked)
        self.reduction_gap_guide = qt.QDoubleSpinBox()
        self.reduction_gap_guide.setRange(self.reduction_gap.minimum, self.reduction_gap.maximum)
        self.reduction_gap_guide.setDecimals(self.reduction_gap.decimals)
        self.reduction_gap_guide.setSingleStep(self.reduction_gap.singleStep)
        self.reduction_gap_guide.setSuffix(self.reduction_gap.suffix)
        self.reduction_gap_guide.setValue(self.reduction_gap.value)
        self.reduction_gap_guide.setToolTip(
            "Same value as 'Reduction gap' in Osteotomy Planning (the two fields are linked): gap left "
            "between the cut faces after reduction. Changes the corrected bone - press 'Show/update "
            "preview' again, then press 'Extrude guide' for the reduction guide.")

        def link(source, target):
            def copy(value):
                if abs(target.value - value) > 1e-9:
                    was = target.blockSignals(True)
                    target.setValue(value)
                    target.blockSignals(was)
            source.valueChanged.connect(copy)
        link(self.reduction_gap, self.reduction_gap_guide)
        link(self.reduction_gap_guide, self.reduction_gap)
        reduction_grid.addWidget(self.reduction_gap_guide, 4, 1)     # its label 'Red. gap' is set above
        # shortening: empty extra holes in the SAW guide continuing the pin row (same step)
        self.shortening_holes_proximal = qt.QSpinBox()
        self.shortening_holes_distal = qt.QSpinBox()
        for box, where in ((self.shortening_holes_proximal, "proximal"), (self.shortening_holes_distal, "distal")):
            box.setRange(0, 4)
            box.setValue(0)
            box.setToolTip(
                f"Bone shortening: empty extra holes in the SAW guide that continue the {where} pin row with the "
                "same step. Then the first pin sits as far from the cut as the pins from each other. After the "
                "first cut: pull the pin next to the cut, set a new pin through the next empty hole and slide the "
                "saw guide one step along the pins - the second cut is exactly parallel, one step further, and the "
                "remaining pins sit where the reduction guide expects them.")
            box.valueChanged.connect(lambda _v: self._on_shortening_holes_changed())
        # (placed with the saw guide parameters below - the holes are built into the saw guide only)
        reduction_grid.addWidget(self.reduction_contact_only_checkbox, 6, 0, 1, 2)
        reduction_grid.addWidget(self.reduction_ring_checkbox, 6, 2, 1, 2)
        self._reduction_pin_buttons = qt.QGridLayout()
        self._reduction_pin_buttons.setContentsMargins(0, 0, 0, 0)
        self._reduction_pin_buttons.setHorizontalSpacing(6)
        self._reduction_pin_buttons.addWidget(self.place_pin_rows_button, 0, 0)
        self._reduction_pin_buttons.addWidget(self.reduction_delete_pins_button, 0, 2)
        for col in range(3):
            self._reduction_pin_buttons.setColumnStretch(col, 1)
        reduction_grid.addLayout(self._reduction_pin_buttons, 7, 0, 1, 4)
        self.reduction_delete_pins_button.setText("Delete all")
        self.pin_row_pattern.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.pin_row_pattern.setMinimumContentsLength(4)
        self.reduction_contact_only_checkbox.setToolTip(
            self.reduction_contact_only_checkbox.toolTip + " 'Clearance' sets that free space.")
        self.reduction_ring_checkbox.setToolTip(
            "Closed frame around all pins: " + self.reduction_ring_checkbox.toolTip)
        for box in (self.pin_row_count, self.pin_row_spacing_proximal, self.pin_row_spacing_distal,
                    self.pin_tilt):
            box.valueChanged.connect(lambda _v: self._pin_rows_changed())
        self.reduction_type.currentIndexChanged.connect(lambda _i: self._update_guide_tool_visibility())
        # same look as the guide parameters below: label | field | label | field, two equal field
        # columns, every field / button as high as 'Extrude guide'
        reduction_grid.setColumnStretch(1, 1)
        reduction_grid.setColumnStretch(3, 1)
        reduction_grid.setVerticalSpacing(4)
        row_height = qt.QPushButton("X").sizeHint.height()
        for widget in (self.pin_row_count, self.pin_row_spacing_proximal, self.pin_row_spacing_distal,
                       self.pin_row_pattern, self.place_pin_rows_button,
                       self.reduction_delete_pins_button, self.pin_tilt, self.reduction_clearance,
                       self.reduction_gap_guide,
                       self.reduction_standoff, self.reduction_bar_diameter):
            widget.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            widget.setMinimumWidth(60)
            widget.setMinimumHeight(row_height)
        self._reduction_row_height = row_height
        self.reduction_options_widget = qt.QWidget()
        self.reduction_options_widget.setLayout(reduction_grid)
        self.reduction_options_widget.setVisible(True)           # shown in reduction mode only (default)
        guide_form.addRow(self.reduction_options_widget)
        self.guide_side_selector = qt.QComboBox()
        self.guide_side_selector.addItems(["Cranial", "Caudal", "Medial", "Lateral"])
        self.guide_side_selector.setToolTip(
            "Side of the bone the guide sits on - the same choice for every bone. Directions come "
            "from the anatomical frame (shaft axis, medial/lateral landmarks, limb side).")
        # Internal only: orients the prepared surface; the footprint is painted all around by hand.
        self.guide_side_selector.setVisible(False)

        def spin(minimum, maximum, value, step, suffix, tip, decimals=1):
            box = qt.QDoubleSpinBox()
            box.setRange(minimum, maximum)
            box.setDecimals(decimals)
            box.setSingleStep(step)
            box.setValue(value)
            box.setSuffix(suffix)
            box.setToolTip(tip)
            return box

        # Internal only: size of the prepared bone-surface region around the cuts (no suggestion).
        self.guide_footprint_width = spin(4.0, 200.0, 80.0, 1.0, " mm", "")
        self.guide_footprint_margin = spin(2.0, 60.0, 12.0, 1.0, " mm",
                                           "How far the suggested area reaches beyond the cuts (room for the pins).")
        self.guide_footprint_margin.setValue(25.0)

        # Surface editing tools (3D view): brush / lasso, add / remove, undo.
        self._guide_tool_buttons = {}
        tools_row = qt.QGridLayout()
        tools_row.setContentsMargins(0, 0, 0, 0)
        tools_row.setHorizontalSpacing(4)
        tools_row.setVerticalSpacing(2)
        # one row: 'Brush' | Brush + | Brush - | size ; below: Delete | Pins delete
        tools_row.setColumnStretch(1, 1)          # three equal field columns after the label
        tools_row.setColumnStretch(2, 1)
        tools_row.setColumnStretch(3, 1)
        self._brush_size_label = qt.QLabel("Brush")
        tools_row.addWidget(self._brush_size_label, 0, 0)
        tool_positions = {"brush_add": (0, 1), "brush_remove": (0, 2), "pins": (3, 1)}   # no lasso tools
        for key, label, tip in (("brush_add", "Brush +", "Colour the surface under the mouse (drag)."),
                                ("brush_remove", "Brush -", "Uncolour the surface under the mouse (drag)."),
                                ("pins", "Edit pins", "Pins on the corrected bone: click on the bone to add a pin (parallel "
                                 "to the others), click a pin to delete it, Cmd/Ctrl + click a pin to move it with the "
                                 "gizmo. The saw guide takes the pins over, pre-angled."),
                                ("trim", "Trim guide", "Cut the finished guide by hand: draw around the part to remove "
                                 "(lasso in the 3D view) - everything of the guide inside it, through its whole depth in "
                                 "the viewing direction, is cut away and the guide rebuilt. The cuts are kept with the "
                                 "guide (also when it is extruded again); 'Undo trim' takes the last one back.")):
            button = qt.QPushButton(label)
            button.setCheckable(True)
            button.setToolTip(tip)
            button.toggled.connect(lambda checked, k=key: self.onGuideToolToggled(k, checked))
            button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            if key in tool_positions:            # 'Trim guide' sits under 'Extrude guide'
                tools_row.addWidget(button, *tool_positions[key])
            self._guide_tool_buttons[key] = button
        # pins are selected by clicking them in the 3D view (reduction guide); the tool button is only
        # used internally for manual pin placement ('Pin distrib.: Manual' -> 'Place pins')
        self._guide_tool_buttons["pins"].setVisible(False)
        self.guide_delete_button = qt.QPushButton("Delete")
        self.guide_delete_button.setToolTip(
            "Delete the whole footprint and the guide body - then paint again "
            "or by painting with Brush +.")
        self.guide_delete_button.clicked.connect(self.onGuideDelete)
        self.guide_delete_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        # brush radius in the brush row (after 'Brush -'); 'Delete' in the row below
        self.guide_brush_radius = spin(0.5, 15.0, 3.0, 0.5, " mm", "Brush radius.")
        self.guide_brush_radius.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self._brush_radius_widget = self.guide_brush_radius
        tools_row.addWidget(self.guide_brush_radius, 0, 3)
        tools_row.addWidget(self.guide_delete_button, 1, 1)        # row 1: Delete (painted footprint) | Pins delete
        self._guide_tools_grid = tools_row
        self.guide_pins_delete_button = qt.QPushButton("Pins delete")
        self.guide_pins_delete_button.setToolTip("Remove all pin marks, sleeves and bores (the guide is rebuilt without pins).")
        self.guide_pins_delete_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.guide_pins_delete_button.clicked.connect(self.onDeletePins)
        tools_row.addWidget(self.guide_pins_delete_button, 1, 2)
        self.guide_undo_trim_button = qt.QPushButton("Undo trim")
        self.guide_undo_trim_button.setToolTip("Take the last manual cut of this guide back (the guide is rebuilt).")
        self.guide_undo_trim_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.guide_undo_trim_button.clicked.connect(self.onUndoGuideTrim)
        self.guide_pin_delete_selected_button = qt.QPushButton("Delete pin")
        self.guide_pin_delete_selected_button.setToolTip(
            "Reduction guide: click a pin in the 3D view to select it (gizmo to move it), then delete it "
            "here or with the Delete key.")
        self.guide_pin_delete_selected_button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.guide_pin_delete_selected_button.clicked.connect(self.onDeleteSelectedPin)
        # in the row of the reduction-guide pin buttons: Place pins | Delete pin | Delete all
        self.guide_pin_delete_selected_button.setMinimumWidth(60)
        self.guide_pin_delete_selected_button.setMinimumHeight(self._reduction_row_height)
        self._reduction_pin_buttons.addWidget(self.guide_pin_delete_selected_button, 0, 1)
        tools_widget = qt.QWidget()
        tools_widget.setLayout(tools_row)
        guide_form.addRow(tools_widget)
        self._update_guide_tool_visibility()
        guide_fields = []
        self.guide_side_only_checkbox = qt.QCheckBox("Guide side only")
        self.guide_side_only_checkbox.checked = False   # always free manual painting
        self.guide_side_only_checkbox.setToolTip(
            "On: brush / lasso only reach the outer bone surface as seen from the guide side. "
            "Off (retouch): they reach any visible bone surface facing you - rotate the view onto "
            "a hollow or a flank and paint it in.")
        self.guide_side_only_checkbox.setVisible(False)

        self.guide_gap = spin(0.0, 2.0, 0.2, 0.05, " mm",
                              "Fit gap: the guide's inner surface is lifted this far off the bone.", decimals=2)
        guide_fields.append(("Fit gap", self.guide_gap))
        self.guide_thickness = spin(1.0, 10.0, 3.0, 0.5, " mm", "Wall thickness of the guide body.")
        guide_fields.append(("Wall thickness", self.guide_thickness))
        for control in (self.guide_gap, self.guide_thickness):
            control.valueChanged.connect(lambda _v: self._refresh_guide_body_if_present())

        def combo(items, default, tip):
            box = qt.QComboBox()
            for item in items:
                box.addItem(item)
            box.setCurrentIndex(items.index(default))
            box.setToolTip(tip)
            box.currentIndexChanged.connect(lambda _i: self._refresh_guide_body_if_present())
            return box
        self.guide_blade = combo(["0.4 mm", "0.6 mm", "0.8 mm", "1.0 mm", "1.27 mm"], "1.0 mm",
                                 "Saw blade thickness. Slot = blade + 0.2 mm clearance; the kerf lies in the wedge.")
        guide_fields.append(("Saw blade", self.guide_blade))
        self.guide_block_height = combo(["4 mm", "5 mm", "6 mm", "8 mm", "10 mm", "12 mm", "15 mm"], "10 mm",
                                        "Height of the saw blocks above the highest bone point (blade guidance). "
                                        "Small dogs: 4-6 mm. The pin sleeves do not depend on it.")
        guide_fields.append(("Slot height", self.guide_block_height))
        self.guide_box_wall = spin(1.0, 4.0, 2.5, 0.5, " mm",
                                   "Wall thickness of the saw box on each side of the slot. Small dogs: 1.0-1.5 mm "
                                   "for a smaller box. The pins may reach right to the box - their bores go into "
                                   "the box wall, at least 1 mm of material is kept between bore and slot.")
        self.guide_box_wall.valueChanged.connect(lambda _v: self._on_box_wall_changed())
        guide_fields.append(("Box wall", self.guide_box_wall))
        guide_fields.append(("+Holes P", self.shortening_holes_proximal))
        guide_fields.append(("+Holes D", self.shortening_holes_distal))
        # corner bridges (3 mm, guide_logic.BRIDGE_WIDTH), hinge stop and hinge strut (off) are fixed - no fields
        self.guide_saw_type = combo(["Slot", "Block"], "Slot",
                                    "Slot: the blade runs in a closed slot (guided on both sides).\n"
                                    "Block: no slot - the guide ends exactly at the cutting plane and the blade "
                                    "runs along its flat face. Closing wedge: the whole wedge between the two "
                                    "faces stays open. Smaller guide, easier to use on small bones.")
        self.guide_wedge_pin = combo(["Auto", "Manual", "Off"], "Auto",
                                     "Saw guide with two slots: pin hole (no sleeve) into the bone wedge that holds "
                                     "the middle piece.\nAuto: position searched automatically (left out if the wedge "
                                     "is too small).\nManual: drag the orange point 'W' in the 3D view - the pin goes "
                                     "through it (dragging 'W' switches to Manual by itself).\nOff: no wedge pin.")
        guide_fields.append(("Wedge pin", self.guide_wedge_pin))
        guide_fields.append(("Saw guide", self.guide_saw_type))
        self.guide_pin = combo(["Auto (bone size)", "1.0 mm", "1.2 mm", "1.6 mm", "1.8 mm", "2.0 mm"], "Auto (bone size)",
                               "Fixation pin diameter. Auto: bone up to 15 mm -> 1.2 mm, larger -> 1.6 mm.\n"
                               "The pin sleeves get a guidance length of 6 x the pin diameter above the bone "
                               "(at least 6 mm, at most 15 mm): 1.0 mm -> 6 mm, 1.2 -> 7.2, 1.6 -> 9.6, 2.0 -> 12.")
        guide_fields.insert(0, ("Pin size", self.guide_pin))        # pin diameter first (top left)
        # parameters two per row (label, field, label, field) - keeps the panel narrow
        fields_grid = qt.QGridLayout()
        fields_grid.setContentsMargins(0, 0, 0, 0)
        fields_grid.setHorizontalSpacing(6)
        fields_grid.setVerticalSpacing(4)                  # a little air between the rows
        self._guide_field_labels = {}
        labels_in_order = [label for label, _f in guide_fields]
        if "+Holes P" in labels_in_order and labels_in_order.index("+Holes P") % 2 == 1:
            guide_fields.insert(labels_in_order.index("+Holes P"), (None, None))   # '+Holes P' | '+Holes D' in one row
        for index, (label, field) in enumerate(guide_fields):
            row, col = divmod(index, 2)
            if field is None:                          # empty cell (keeps a pair of fields in one row)
                continue
            text = qt.QLabel(label)
            self._guide_field_labels[label] = (text, field)
            target = fields_grid
            if label == "Saw guide":                   # own row under the brush tools: Saw guide | type
                target = self._guide_tools_grid
                row, col = 2, 0
            target.addWidget(text, row, 2 * col)
            field.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            field.setMinimumWidth(60)
            field.setMinimumHeight(self._reduction_row_height)     # same row height as the buttons
            if isinstance(field, qt.QComboBox):
                field.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
                field.setMinimumContentsLength(4)
            target.addWidget(field, row, 2 * col + 1)
        fields_grid.setColumnStretch(1, 1)
        fields_grid.setColumnStretch(3, 1)
        # one label width for both grids (reduction block above, parameters here): the fields of both
        # line up in two equal columns
        all_labels = (list(getattr(self, "_reduction_labels", [])) + [t for t, _f in self._guide_field_labels.values()]
                      + ([self._brush_size_label] if getattr(self, "_brush_size_label", None) is not None else []))
        label_width = max(label.sizeHint.width() for label in all_labels) if all_labels else 0
        for label in all_labels:
            label.setFixedWidth(label_width)
        self._guide_label_width = label_width
        fields_widget = qt.QWidget()
        fields_widget.setLayout(fields_grid)
        guide_form.addRow(fields_widget)
        # MaMaMia trochlear prosthesis (Intrauma): guide pin as one more sleeve of the femoral saw guide
        self.sulcus_pin_button = qt.QPushButton("MaMaMia prosthesis")
        self.sulcus_pin_button.setCheckable(True)
        self.sulcus_pin_button.setToolTip(
            "Femur, saw guide only: guide pin for the MaMaMia trochlear prosthesis (Intrauma) as one more sleeve of "
            "the guide. The pin stays perpendicular to the condylar axis; its gizmo shifts it in the frontal "
            "plane (arrows) and tilts it in the sagittal plane (ring). Start: on the trochlea between the "
            "condyles, drilled cranial -> caudal. Built in with 'Extrude guide'.")
        self.guide_sulcus_pin = combo(list(self.SULCUS_DIAMETERS), "1.6 mm",
                                      "Diameter of the MaMaMia guide pin - the same sizes as the fixation pins.")
        self.sulcus_depth = spin(0.0, 10.0, 2.0, 0.25, " mm",
                                 "Depth of the trochlear cut below the pin's entry into the bone, along the pin.",
                                 decimals=2)
        sulcus_grid = qt.QGridLayout()
        sulcus_grid.setContentsMargins(0, 0, 0, 0)
        sulcus_grid.setHorizontalSpacing(6)
        sulcus_grid.setVerticalSpacing(4)
        sulcus_pin_label, sulcus_depth_label = qt.QLabel("Pin \u00d8"), qt.QLabel("Cut depth")
        for widget in (self.sulcus_pin_button, self.guide_sulcus_pin, self.sulcus_depth):
            widget.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            widget.setMinimumWidth(60)
            widget.setMinimumHeight(self._reduction_row_height)
        # trochlea guide (3rd guide): variant and fixation pins in place of the 'MaMaMia prosthesis' switch
        self.trochlea_variant = combo(list(self.SAW_TROCHLEA_ITEMS), "None",
                                      "Saw guide: 'None' or 'MaMaMia pin' (pin sleeve built into the femoral saw guide). "
                                      "Trochlea guide: 'MaMaMia pin' = sleeve over the pin axis for the MaMaMia "
                                      "cutter; 'PGR cut' = saw slot in the cut plane of the trochlea (perpendicular "
                                      "to the pin axis, 'Cut depth' below the pin entry).")
        self.trochlea_pins_button = qt.QPushButton("Fixation pins")
        self.trochlea_pins_button.setToolTip(
            "Trochlea guide: click on the bone to set a fixation pin (click it again to remove it); 2-3 pins, "
            "parallel to the pin axis, outside the PGR resection. 'Finish pins' builds them.")
        for widget in (self.trochlea_variant, self.trochlea_pins_button):
            widget.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            widget.setMinimumWidth(60)
            widget.setMinimumHeight(self._reduction_row_height)
        sulcus_grid.addWidget(self.sulcus_pin_button, 0, 0, 1, 2)
        self.sulcus_pin_button.setVisible(False)      # internal state - set via 'Trochlea: None / MaMaMia pin'
        # trochlea variant behind 'Saw guide' in its row: Saw guide | type | Trochlea | variant
        self._trochlea_variant_label = qt.QLabel("Trochlea")
        self._trochlea_variant_label.setVisible(False)
        self._guide_tools_grid.addWidget(self._trochlea_variant_label, 2, 2, qt.Qt.AlignRight | qt.Qt.AlignVCenter)
        self._guide_tools_grid.addWidget(self.trochlea_variant, 2, 3)
        # no 'Fixation pins' button: the trochlea guide is built without fixation pins
        sulcus_grid.addWidget(sulcus_pin_label, 1, 0)
        sulcus_grid.addWidget(self.guide_sulcus_pin, 1, 1)
        # 'Cut depth' sits behind 'Trochlea' (row of the guide tools), placed in _sync_sulcus_visibility
        self._sulcus_depth_label = sulcus_depth_label
        self._sulcus_pin_label = sulcus_pin_label           # 'Pin Ø' too: placed with 'Trochlea'
        sulcus_grid.addWidget(sulcus_depth_label, 1, 2)
        sulcus_grid.addWidget(self.sulcus_depth, 1, 3)
        for label in (sulcus_pin_label, sulcus_depth_label):
            label.setFixedWidth(self._guide_label_width)
        sulcus_grid.setColumnStretch(1, 1)
        sulcus_grid.setColumnStretch(3, 1)
        sulcus_widget = qt.QWidget()
        sulcus_widget.setLayout(sulcus_grid)
        guide_form.addRow(sulcus_widget)
        self._sulcus_widget = sulcus_widget                 # saw guide (femur) only
        self.sulcus_pin_button.toggled.connect(lambda _on: self._on_sulcus_pin_changed())
        self.guide_sulcus_pin.currentIndexChanged.connect(lambda _i: self._on_sulcus_pin_changed())
        self.sulcus_depth.valueChanged.connect(lambda _v: self._on_sulcus_pin_changed())
        self.trochlea_variant.currentIndexChanged.connect(lambda _i: self._on_trochlea_variant_changed())
        self.trochlea_pins_button.clicked.connect(self.onTrochleaPins)
        self.trochlea_variant.setVisible(False)
        self.trochlea_pins_button.setVisible(False)
        self._update_guide_tool_visibility()        # again, now that the parameter fields exist
        self.guide_extrude_button = qt.QPushButton("Extrude guide body")
        self.guide_extrude_button.clicked.connect(self.onExtrudeGuideBody)
        self.guide_export_button = qt.QPushButton("Export guides...")
        self.guide_export_button.setToolTip(
            "Save ALL finished guides (osteotomy and reduction guide, femur and tibia) as binary STLs in mm "
            "into one folder - always the last guide built for each bone and type. The file names carry "
            "side, bone and type: name-number-fem/tib-dx/sx-cut/red.stl.")
        self.guide_export_button.clicked.connect(self.onExportAllGuides)
        self.guide_label_mode = qt.QComboBox()
        self.guide_label_mode.addItems(["Label: break-off tag", "Label: on the guide", "No label"])
        self.guide_label_mode.setToolTip(
            "Label with patient no., bone, side and an arrow to proximal - built with 'Extrude guide'. "
            "'Break-off tag': a small plate at the proximal end of the guide on a thin neck, broken off with "
            "pliers when no longer needed. 'On the guide': raised text on a free flat area of the guide.")
        # workflow order: Extrude | Label, Trim guide | Undo trim, below Export guides | Export bone STL | Export corrected bone
        self.guide_extrude_button.setText("Extrude guide")
        self.guide_extrude_button.setToolTip("Build the guide body (guide body, saw blocks / pin bosses, label).")
        self.guide_export_bone_button = qt.QPushButton("Export bone STL...")
        self.guide_export_bone_button.setToolTip(
            "Save the segmented bone as a binary STL in mm (CT coordinates) - e.g. to print a bone model "
            "for test-fitting the guide.")
        self.guide_export_bone_button.clicked.connect(lambda: self.onExportBoneStl(self.guide_status))
        self.export_corrected_bone_button = qt.QPushButton("Export corrected bone...")
        self.export_corrected_bone_button.setToolTip(
            "The osteotomised bone in its PLANNED position as ONE closed STL: fixed and moved fragment "
            "(incl. fine shift), the gap between the cut faces bridged, so the printed model is one "
            "connected piece (e.g. to pre-contour the plate). CT coordinates, mm. Side and bone as chosen "
            "above; needs the correction preview. Femur with 'MaMaMia prosthesis' on: the external disc of the "
            "sulcus (the shown cut plane, 'Cut depth' below the pin entry) is cut off the model.")
        self.export_corrected_bone_button.clicked.connect(lambda: self.onExportCorrectedBoneStl(self.guide_status))
        # the three export buttons in the grey of the guide section header
        for button in (self.guide_export_button, self.guide_export_bone_button, self.export_corrected_bone_button):
            button.setStyleSheet(
                "QPushButton { background-color: #718096; color: white; border: 1px solid #5a677d; "
                "border-radius: 4px; padding: 3px 6px; }"
                "QPushButton:hover { background-color: #8492a8; }"
                "QPushButton:pressed { background-color: #5a677d; }"
                "QPushButton:disabled { background-color: #b9c0cb; color: #eef0f3; }")
        extrude_row = qt.QGridLayout()
        extrude_row.setContentsMargins(0, 0, 0, 0)
        extrude_row.setHorizontalSpacing(6)
        extrude_row.setVerticalSpacing(2)
        for index, button in enumerate((self.guide_extrude_button, self.guide_label_mode)):
            button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            button.setMinimumWidth(60)
            extrude_row.addWidget(button, 0, index)
        # manual trim of the finished guide: right after 'Extrude guide'
        for index, button in enumerate((self._guide_tool_buttons["trim"], self.guide_undo_trim_button)):
            button.setMinimumWidth(60)
            extrude_row.addWidget(button, 1, index)
        export_row = qt.QHBoxLayout()
        export_row.setContentsMargins(0, 0, 0, 0)
        export_row.setSpacing(6)
        for button in (self.guide_export_button, self.guide_export_bone_button, self.export_corrected_bone_button):
            button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            button.setMinimumWidth(60)
            export_row.addWidget(button, 1)
        extrude_row.addLayout(export_row, 2, 0, 1, 2)
        self.export_report_button = qt.QPushButton("Export planning report (PDF)...")
        self.export_report_button.setToolTip(
            "One PDF for the patient file: all measurements, target values and calculated corrections, the "
            "correction preview and the guides (state, key values, pins) of every bone of this side, the guide "
            "settings and a picture of the 3D view.")
        self.export_report_button.clicked.connect(lambda: self.onExportPlanningReport(self.guide_status))
        self.export_report_button.setMinimumHeight(self._reduction_row_height)
        extrude_row.addWidget(self.export_report_button, 3, 0, 1, 2)
        # last row: the finished guides alone in 3D (no bone, no gizmos) - for checking / screenshots
        self.guides_only_button = qt.QPushButton("Show finished guides only")
        self.guides_only_button.setCheckable(True)
        self.guides_only_button.setToolTip(
            "Shows only the built saw and reduction guides of this bone in the 3D view - bone, fragments, "
            "landmarks, planes and gizmos are hidden. Press again to show everything as before.")
        self.guides_only_button.setMinimumHeight(self._reduction_row_height)
        self.guides_only_button.toggled.connect(self.onShowGuidesOnly)
        extrude_row.addWidget(self.guides_only_button, extrude_row.rowCount(), 0, 1, 2)
        extrude_row.setColumnStretch(0, 1)
        extrude_row.setColumnStretch(1, 1)
        extrude_widget = qt.QWidget()
        extrude_widget.setLayout(extrude_row)
        guide_form.addRow(extrude_widget)


        self.guide_status = StatusLabel("No footprint yet.", compact_lines=12)
        self.guide_status.setWordWrap(True)
        self.guide_status.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        guide_form.addRow("Status", self.guide_status)
        # the form's own labels (Guide, Label, Bone opacity, Status) as wide as the grid labels:
        # one common field column for the whole guide panel
        for row in range(guide_form.rowCount()):
            item = guide_form.itemAt(row, qt.QFormLayout.LabelRole)
            if item is not None and item.widget() is not None and getattr(self, "_guide_label_width", 0):
                item.widget().setFixedWidth(self._guide_label_width)
        self._unify_panel_spacing()
        self._guide_observers = []
        self._guide_drag = False
        self._guide_active_tool = None
        self._finish_limb_bar()

        # After a full UI rebuild (this whole setup() re-runs on every module Reload), Qt/macOS
        # occasionally doesn't repaint the panel immediately. Do NOT flush events here
        # (slicer.app.processEvents()): setup() runs while Slicer is still building the module -
        # the panel is not yet inside Slicer's module panel, so it is a window of its own. Flushing
        # events then lets macOS show it as a separate window - with Slicer in full screen on
        # ANOTHER Space (desktop) - and the click in the module list is half consumed (Doggybone
        # had to be chosen several times). Repaint once the panel is in place instead.
        qt.QTimer.singleShot(0, self._repaint_module_panel)
        qt.QTimer.singleShot(200, self._repaint_module_panel)

    def _repaint_module_panel(self):
        """Repaint the module panel once Slicer has put it into its dock (see the end of setup)."""
        try:
            widget = self.parent
            if widget is None or widget.window() is not slicer.util.mainWindow():
                return                       # not embedded (yet) - never show a window of its own
            widget.update()
            widget.repaint()
        except Exception:
            logging.exception("Doggybone: panel repaint failed (continuing)")



    def onSaveScreenshot(self):
        file_name = qt.QFileDialog.getSaveFileName(
            slicer.util.mainWindow(), "Save screenshot", "", "PNG (*.png)")
        if not file_name:
            return
        if not file_name.lower().endswith(".png"):
            file_name += ".png"
        try:
            # ScreenCapture is a standard Slicer core module - captureImageFromView renders the
            # actual OpenGL content of the given view, which a plain QWidget.grab() can't
            # reliably do for a VTK render view.
            import ScreenCapture
            capture_logic = ScreenCapture.ScreenCaptureLogic()
            view = main_3d_widget().threeDView()
            capture_logic.captureImageFromView(view, file_name)
            self.correction_status.setText(f"Screenshot saved: {file_name}")
        except Exception as e:
            self.correction_status.setText(f"Screenshot failed: {e}")

    def _export_file_name(self, *parts):
        """Default STL file name: patient name - patient number - parts ('fem' / 'tib', 'dx' / 'sx',
        'red' / 'cut'), e.g. 'Bello-1234-fem-dx-cut.stl'; the bone alone: 'Bello-1234.stl'. Empty fields are left out,
        characters not allowed in file names are replaced."""
        name = self.patient_name.text.strip() if getattr(self, "patient_name", None) else ""
        number = self.patient_number.text.strip() if getattr(self, "patient_number", None) else ""
        fields = [re.sub(r'[\\/:*?"<>|]+', "_", field).strip() for field in (name, number) + parts]
        fields = [field for field in fields if field]
        return "-".join(fields or ["Doggybone"]) + ".stl"

    # landmarks inside each bone that seed its separation (shaft / head - not the joint surfaces)
    SPLIT_SEED_LANDMARKS = {
        "Femur": ("femur head", "femur neck", "Femur midpoint 33%", "Femur midpoint 50%"),
        "Tibia": ("proximal tibia midpoint", "distal tibia midpoint"),
    }

    def _split_seed_names(self, bone):
        names = self.SPLIT_SEED_LANDMARKS.get(bone.name)
        if names is None:
            names = tuple(bone.shaft_axis_landmarks) + tuple(
                name for name in bone.proximal_fallback_landmarks if bone.landmark_keyword in name.lower())
        return names

    def _single_bone_polydata(self, bone_name, side):
        """Closed surface of ONE bone of the segmentation (femur and tibia share one segment and touch in
        the knee): marker watershed on the CT with the landmarks of every bone as seeds
        (DoggyboneLib.bone_split). Returns (polydata or None, message). Cached per segmentation /
        landmark state."""
        from DoggyboneLib import bone_split
        from vtk.util.numpy_support import vtk_to_numpy
        segmentation_node = slicer.mrmlScene.GetFirstNodeByName(self.SEGMENTATION_NODE_NAME)
        if segmentation_node is None or segmentation_node.GetSegmentation().GetNumberOfSegments() == 0:
            return None, "No bone segmentation - segment the bone first."
        segmentation = segmentation_node.GetSegmentation()
        segment_id = segmentation.GetNthSegmentID(0)
        segment = segmentation.GetSegment(segment_id)
        points = self._landmark_points(side)
        seeds_ras = {bone.name: [points[name] for name in self._split_seed_names(bone) if name in points]
                     for bone in self.BONES}
        if not seeds_ras.get(bone_name):
            return None, (f"Place the {bone_name.lower()} landmarks ({side.lower()}) first - "
                          f"'{', '.join(self._split_seed_names(self.BONES.get(bone_name)))}' mark the bone for the separation.")
        key = (segmentation_node.GetID(), segmentation_node.GetMTime(), segment.GetMTime(), side,
               tuple((name, tuple(round(float(x), 2) for p in pts for x in p)) for name, pts in sorted(seeds_ras.items())))
        cache = getattr(self, "_bone_split_cache", None)
        if cache is None or cache[0] != key:
            labelmap = slicer.vtkOrientedImageData()
            if not segmentation_node.GetBinaryLabelmapRepresentation(segment_id, labelmap):
                return None, "Could not read the binary labelmap of the segmentation."
            extent = labelmap.GetExtent()
            shape = (extent[5] - extent[4] + 1, extent[3] - extent[2] + 1, extent[1] - extent[0] + 1)
            mask = vtk_to_numpy(labelmap.GetPointData().GetScalars()).reshape(shape) > 0
            matrix = vtk.vtkMatrix4x4()
            labelmap.GetImageToWorldMatrix(matrix)
            image_to_world = np.array([[matrix.GetElement(r, c) for c in range(4)] for r in range(4)])
            world_to_image = np.linalg.inv(image_to_world)
            spacing_kji = np.linalg.norm(image_to_world[:3, :3], axis=0)[::-1]
            offset = np.array([extent[0], extent[2], extent[4]], float)
            seeds = {name: [((world_to_image @ np.r_[p, 1.0])[:3] - offset)[::-1] for p in pts]
                     for name, pts in seeds_ras.items()}
            intensity = self._ct_on_labelmap_grid(labelmap)
            if intensity is not None:
                labels, info = bone_split.split_watershed(mask, intensity, spacing_kji, seeds)
            else:
                labels, info = bone_split.split(mask, spacing_kji, seeds)
            surfaces = {}
            for index, name in enumerate(info["bones"], start=1):
                surfaces[name] = self._closed_surface_from_mask(labels == index, labelmap, segmentation)
            cache = (key, surfaces, info)
            self._bone_split_cache = cache
        _key, surfaces, info = cache
        polydata = surfaces.get(bone_name)
        if polydata is None or polydata.GetNumberOfPoints() == 0:
            return None, f"The {bone_name.lower()} could not be found in the segmentation."
        missing = [name for name in info.get("missing", []) if name != bone_name]
        note = (f"Landmarks of the {', '.join(n.lower() for n in missing)} are missing - everything connected to "
                f"the {bone_name.lower()} is included." if missing else
                f"{bone_name} separated from the other bones (pieces without landmarks, e.g. patella, left out).")
        return polydata, note

    def _ct_on_labelmap_grid(self, labelmap):
        """CT values on the voxel grid of the labelmap (k, j, i), or None without a CT."""
        ct = self._corrected_ct_source_volume() if hasattr(self, "_corrected_ct_source_volume") else None
        if ct is None or ct.GetImageData() is None:
            return None
        extent = labelmap.GetExtent()
        label_matrix = vtk.vtkMatrix4x4()
        labelmap.GetImageToWorldMatrix(label_matrix)
        ct_matrix = vtk.vtkMatrix4x4()
        ct.GetIJKToRASMatrix(ct_matrix)
        L = np.array([[label_matrix.GetElement(r, c) for c in range(4)] for r in range(4)])
        C = np.array([[ct_matrix.GetElement(r, c) for c in range(4)] for r in range(4)])
        if ct.GetParentTransformNode() is None and np.allclose(L, C, atol=1e-4):
            dims = ct.GetImageData().GetDimensions()
            if extent[0] >= 0 and extent[2] >= 0 and extent[4] >= 0 and extent[1] < dims[0] \
                    and extent[3] < dims[1] and extent[5] < dims[2]:
                return slicer.util.arrayFromVolume(ct)[extent[4]:extent[5] + 1, extent[2]:extent[3] + 1,
                                                       extent[0]:extent[1] + 1]
        # other grid: resample the CT onto the labelmap voxels
        to_ct = vtk.vtkMatrix4x4()
        world_to_ct = np.linalg.inv(C)
        if ct.GetParentTransformNode() is not None:
            parent = vtk.vtkMatrix4x4()
            ct.GetParentTransformNode().GetMatrixTransformToWorld(parent)
            world_to_ct = world_to_ct @ np.linalg.inv(
                np.array([[parent.GetElement(r, c) for c in range(4)] for r in range(4)]))
        M = world_to_ct @ L
        for r in range(4):
            for c in range(4):
                to_ct.SetElement(r, c, M[r, c])
        reslice = vtk.vtkImageReslice()
        source = vtk.vtkImageData()
        source.ShallowCopy(ct.GetImageData())
        source.SetOrigin(0, 0, 0)
        source.SetSpacing(1, 1, 1)
        reslice.SetInputData(source)
        reslice.SetResliceAxes(to_ct)
        reslice.SetOutputExtent(extent)
        reslice.SetOutputOrigin(0, 0, 0)
        reslice.SetOutputSpacing(1, 1, 1)
        reslice.SetInterpolationModeToLinear()
        reslice.Update()
        from vtk.util.numpy_support import vtk_to_numpy
        shape = (extent[5] - extent[4] + 1, extent[3] - extent[2] + 1, extent[1] - extent[0] + 1)
        return vtk_to_numpy(reslice.GetOutput().GetPointData().GetScalars()).reshape(shape)

    def _closed_surface_from_mask(self, binary, labelmap, segmentation):
        """Closed surface of a binary mask on the labelmap grid, with the smoothing of the segmentation."""
        from vtk.util.numpy_support import vtk_to_numpy
        image = slicer.vtkOrientedImageData()
        image.SetExtent(labelmap.GetExtent())
        image.SetSpacing(1, 1, 1)
        image.SetOrigin(0, 0, 0)
        matrix = vtk.vtkMatrix4x4()
        labelmap.GetImageToWorldMatrix(matrix)
        image.SetImageToWorldMatrix(matrix)
        image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
        vtk_to_numpy(image.GetPointData().GetScalars())[:] = binary.astype(np.uint8).ravel()
        temp = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Doggybone temp bone split")
        try:
            for name in ("Smoothing factor", "Decimation factor", "Compute surface normals"):
                value = segmentation.GetConversionParameter(name)
                if value:
                    temp.GetSegmentation().SetConversionParameter(name, value)
            segment_id = temp.GetSegmentation().AddEmptySegment("bone")
            slicer.vtkSlicerSegmentationsModuleLogic.SetBinaryLabelmapToSegment(image, temp, segment_id)
            temp.CreateClosedSurfaceRepresentation()
            surface = vtk.vtkPolyData()
            surface.DeepCopy(temp.GetSegmentation().GetSegment(segment_id).GetRepresentation(
                slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()))
        finally:
            slicer.mrmlScene.RemoveNode(temp)
        return surface

    def onExportBoneStl(self, status=None):
        """Binary STL of the segmented bone in mm, in the CT coordinates. With 'Femur' / 'Tibia' chosen in
        the level bar only THAT bone (separated from the other bones of the segmentation, see
        _single_bone_polydata); on 'Overview' the whole segmentation. status: the label for the result
        (segmentation or guide panel)."""
        if not hasattr(status, "setText"):
            status = self.segmentation_status
        level = self.current_limb_level() if hasattr(self, "current_limb_level") else "Overview"
        side = self.limb_side.currentText if getattr(self, "limb_side", None) is not None else "Right"
        note = ""
        parts = ()
        if level in list(self.BONES.names):
            status.setText(f"Separating the {level.lower()} from the other bones ...")
            slicer.app.processEvents()
            with slicer.util.tryWithErrorDisplay("Separating the bone failed.", waitCursor=True):
                polydata, note = self._single_bone_polydata(level, side)
            if polydata is None:
                status.setText(note or "Separating the bone failed.")
                return
            parts = (level.lower(), "dx" if side == "Right" else "sx")          # e.g. ...-femur-sx.stl
        else:
            polydata = self._get_bone_polydata()
            parts = ("bone",)                                                # whole segmentation: ...-bone.stl
        if polydata is None or polydata.GetNumberOfPoints() == 0:
            status.setText("No bone segmentation to export - segment the bone first.")
            return
        default_name = self._export_file_name(*parts)           # name-number-femur-dx.stl / -bone.stl
        start_dir = getattr(self, "_last_stl_dir", None) or qt.QDir.homePath()
        title = f"Export {level.lower()}" if len(parts) > 1 else "Export segmented bone"
        path = qt.QFileDialog.getSaveFileName(slicer.util.mainWindow(), title,
                                              os.path.join(start_dir, default_name), "STL (*.stl)")
        if not path:
            status.setText(note)
            return
        if not path.lower().endswith(".stl"):
            path += ".stl"
        # pin tracts of the planned guides of THIS bone and side as holes (pin \u00d8 + clearance)
        tract_note = ""
        if len(parts) > 1 and level == self.osteotomy_bone.currentText and side == self.osteotomy_side.currentText:
            cylinders = []
            if hasattr(self, "_osteotomy_pin_tracts"):
                cylinders += [c for c, _segment, _label in self._osteotomy_pin_tracts()[0]]
            if hasattr(self, "_trochlea_pin_tracts"):
                cylinders += [c for c, _label in self._trochlea_pin_tracts()]
            if cylinders:
                from DoggyboneLib import bone_export
                status.setText(f"Drilling {len(cylinders)} pin tract(s) into the {level.lower()} ...")
                slicer.app.processEvents()
                with slicer.util.tryWithErrorDisplay("Pin tracts failed.", waitCursor=True):
                    polydata, info = bone_export.solid_union([polydata], voxel=0.25, exclude=cylinders)
                tract_note = (f"{len(cylinders)} pin tract(s) as holes (pin \u00d8 + "
                              f"{self.PIN_TRACT_CLEARANCE:.1f} mm), voxel {info.get('voxel', 0.25):.2f} mm")
        elif len(parts) > 1:
            tract_note = (f"No pin tracts: the pins are planned for the {self.osteotomy_side.currentText.lower()} "
                          f"{self.osteotomy_bone.currentText.lower()} (choose that bone / side to include them).")
        note = "\n".join(t for t in (note, tract_note) if t)
        triangles = vtk.vtkTriangleFilter()
        triangles.SetInputData(polydata)
        writer = vtk.vtkSTLWriter()
        writer.SetInputConnection(triangles.GetOutputPort())
        writer.SetFileName(path)
        writer.SetFileTypeToBinary()
        if not writer.Write():
            status.setText(f"Export failed: {path}")
            return
        self._last_stl_dir = os.path.dirname(path)
        b = polydata.GetBounds()
        status.setText(
            f"{level if len(parts) > 1 else 'Bone'} exported: {path}\n({b[1] - b[0]:.1f} x {b[3] - b[2]:.1f} x "
            f"{b[5] - b[4]:.1f} mm, {polydata.GetNumberOfCells()} triangles)" + (f"\n{note}" if note else ""))

    def _ensure_landmark_observers(self):
        """Observe the landmark node of BOTH sides - also a node that was created later (new case,
        imported landmarks, scene reload): placing / moving / importing a landmark refreshes the
        current values and the calculated corrections."""
        observed = {node.GetID() for node, _tag in getattr(self, "_landmark_observers", [])
                    if node is not None and slicer.mrmlScene.IsNodePresent(node)}
        self._landmark_observers = [(n, t) for n, t in getattr(self, "_landmark_observers", [])
                                    if n is not None and slicer.mrmlScene.IsNodePresent(n)]
        for panel in (getattr(self, "left_panel", None), getattr(self, "right_panel", None)):
            node = slicer.mrmlScene.GetNodeByID(getattr(panel, "markup_node_id", "") or "") if panel else None
            if node is None or node.GetID() in observed:
                continue
            for event in (slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
                          slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent,
                          slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
                          slicer.vtkMRMLMarkupsNode.PointRemovedEvent):
                self._landmark_observers.append((node, node.AddObserver(event, self._schedule_values_refresh)))
            # a point deleted with Slicer's own tools (right click, markups toolbar): re-link by name
            self._landmark_observers.append((node, node.AddObserver(
                slicer.vtkMRMLMarkupsNode.PointRemovedEvent,
                lambda caller, event, panel=panel: self._schedule_point_removed(panel))))
            observed.add(node.GetID())

    def _sync_landmark_placement(self):
        """Measurements section closed: the current landmark stops (no place mode, points locked);
        opened: the current landmark of the active measurement can be set / moved again."""
        panel = self._current_panel() if hasattr(self, "_current_panel") else None
        current = panel.measurement_stack.currentWidget() if panel is not None else None
        if current is None:
            return
        landmark_widget = current.landmark_stack.currentWidget()
        if landmark_widget is None:
            return
        if self._measurements_collapsible.collapsed:
            landmark_widget.landmark.stop_interaction()
        elif getattr(current, "enabled", False):
            current._resume_current_landmark()

    def _on_measurements_opened(self):
        """Measuring and planning exclude each other: the measurements work on the ORIGINAL dataset, so
        the osteotomy / guide sections close and every preview is hidden."""
        for name in ("_osteotomy_collapsible", "_guide_collapsible"):
            box = getattr(self, name, None)
            if box is not None and not box.collapsed:
                box.collapsed = True
        self._show_original_dataset()
        panel = self._current_panel() if hasattr(self, "_current_panel") else None
        current = panel.measurement_stack.currentWidget() if panel is not None else None
        if current is not None and not getattr(current, "enabled", False):
            panel.activate()                             # a measurement is active: its landmarks can be placed

    def _on_planning_section_opened(self, show):
        box = getattr(self, "_measurements_collapsible", None)
        if box is not None and not box.collapsed:
            box.collapsed = True                        # planning view: the measurements section closes
        show()

    def _schedule_point_removed(self, panel):
        if getattr(self, "_point_removed_pending", False):
            return
        self._point_removed_pending = True

        def run():
            self._point_removed_pending = False
            try:
                self._on_landmark_point_removed(panel)
            except Exception:
                logging.exception("Doggybone: re-linking after a deleted point failed (continuing)")
        qt.QTimer.singleShot(0, run)

    def _on_landmark_point_removed(self, panel):
        """A control point was REMOVED from the landmark list (not the module's 'Delete', which keeps it
        as '<name> (deleted)'): every landmark index behind it has shifted. All landmarks of that side are
        re-linked by name; a landmark whose point is gone is un-placed and everything drawn for it
        (cross-section contour, sphere, axes, values) disappears."""
        node = slicer.mrmlScene.GetNodeByID(getattr(panel, "markup_node_id", "") or "")
        if node is None:
            return
        labels = [node.GetNthControlPointLabel(i) for i in range(node.GetNumberOfControlPoints())]
        stale = [l for l in panel.landmarks if l.placed and (l._id is None or l._id >= len(labels)
                                                              or labels[l._id] != l.name)]
        if not stale:
            return
        was_placed = {l.name for l in panel.landmarks if l.placed}
        for landmark in panel.landmarks:
            if landmark.placed:
                landmark._id, landmark.placed = None, False
        self._relink_existing_landmarks(panel)
        for landmark in panel.landmarks:
            if landmark.name in was_placed and not landmark.placed:
                cleanup = (("_outline_visible", (False,)), ("_remove_sphere_preview", ()), ("_hide_radius_handle", ()))
                for method, args in cleanup:             # contour of a centred point, sphere / radius handle
                    if hasattr(landmark, method):
                        try:
                            getattr(landmark, method)(*args)
                        except Exception:
                            logging.exception("Doggybone: cleaning up a deleted landmark failed (continuing)")
                if hasattr(landmark, "section_frame"):
                    landmark.section_frame = None
                for callback in landmark.change_callbacks:
                    callback()
        current = panel.measurement_stack.currentWidget() if hasattr(panel, "measurement_stack") else None
        if current is not None and getattr(current, "enabled", False):
            current.update_measurement()
            if hasattr(current, "_resume_current_landmark"):
                current._resume_current_landmark()

    def _schedule_values_refresh(self, caller=None, event=None):
        if getattr(self, "_predicting_landmarks", False):
            return              # temporary landmark moves of the correction solver (positions are restored)
        if getattr(self, "_values_refresh_pending", False):
            return
        self._values_refresh_pending = True

        def run():
            self._values_refresh_pending = False
            try:
                self._on_target_values_changed()
            except Exception:
                logging.exception("Doggybone: refreshing the calculated corrections failed (continuing)")
            try:
                self._update_laterality_status()
            except Exception:
                logging.exception("Doggybone: side check failed (continuing)")
            try:
                self._refresh_overview()                  # only while the overview section is open
            except Exception:
                logging.exception("Doggybone: overview refresh failed (continuing)")
        qt.QTimer.singleShot(300, run)

    def _on_scene_reset(self, caller=None, event=None):
        # the segmented CT is gone with the old scene - snapping must not use the stale node
        self._bone_volume_node = None
        landmark_logic.set_bone_volume(None)
        if getattr(self, "_scene_reset_pending", False):
            return
        self._scene_reset_pending = True
        # Rebuild only while this module is shown: a reload in the background (e.g. a DICOM import
        # while another module is open) detaches the panel from the module panel on macOS - it then
        # appears as a separate window and the module menu no longer switches to it. Otherwise the
        # rebuild waits until the module is entered.
        if slicer.util.selectedModule() == self.moduleName:
            qt.QTimer.singleShot(0, lambda: slicer.util.reloadScriptedModule(self.moduleName))
        else:
            self._reload_on_enter = True

    PANEL_SPACING = 3        # px between buttons / fields - the same as in the segmentation panel

    def _unify_panel_spacing(self):
        """Osteotomy and guide panel: the same gap between all buttons and fields as in the segmentation
        panel (their button grids used 2 px vertically and 4-6 px horizontally)."""
        for box in (getattr(self, "_osteotomy_collapsible", None), getattr(self, "_guide_collapsible", None)):
            if box is None:
                continue
            layouts = [box.layout()] + list(box.findChildren(qt.QLayout))
            for layout in layouts:
                if layout is None:
                    continue
                if isinstance(layout, (qt.QGridLayout, qt.QFormLayout)):
                    layout.setHorizontalSpacing(self.PANEL_SPACING)
                    layout.setVerticalSpacing(self.PANEL_SPACING)
                elif isinstance(layout, qt.QBoxLayout):
                    layout.setSpacing(self.PANEL_SPACING)

    def _redraw_module_panel(self):
        """macOS: after switching modules the module panel sometimes keeps showing the previous module
        until the window is clicked again or loses focus - repaint it once the switch is done."""
        def redraw():
            try:
                window = slicer.util.mainWindow()
                if self.parent is not None:
                    self.parent.update()
                if window is not None:
                    window.update()
                    window.repaint()
            except Exception:
                logging.exception("Doggybone: module panel redraw failed (continuing)")
        for delay in (0, 100, 300):
            qt.QTimer.singleShot(delay, redraw)

    def _on_layout_changed(self, *_args):
        if hasattr(self, "_compare_layout_changed"):
            qt.QTimer.singleShot(0, self._compare_layout_changed)
        def redraw():
            try:
                slicer.util.forceRenderAllViews()
                window = slicer.util.mainWindow()
                if window is not None:
                    window.update()
                    window.repaint()
            except Exception:
                logging.exception("Doggybone: redraw after layout change failed (continuing)")
        for delay in (0, 150, 500):
            qt.QTimer.singleShot(delay, redraw)

    def cleanup(self):
        try:
            slicer.app.layoutManager().layoutChanged.disconnect(self._on_layout_changed)
        except Exception:
            pass

        # every teardown step on its own: one failing step must not leave the others' observers behind
        def step(name, function):
            try:
                function()
            except Exception:
                logging.exception(f"Doggybone: clean-up step '{name}' failed (continuing)")

        if getattr(self, "_osteotomy_fitter", None) is not None:
            step("osteotomy section fitter", self._osteotomy_fitter.stop)

        def remove_landmark_observers():
            for node, tag in getattr(self, "_landmark_observers", []):
                try:
                    node.RemoveObserver(tag)
                except Exception:
                    pass
            self._landmark_observers = []

        def remove_scene_observers():
            for tag in getattr(self, "_scene_observers", []):
                slicer.mrmlScene.RemoveObserver(tag)
            self._scene_observers = []

        step("centering observers", self._remove_centering_observers)
        step("condyle circle observers", self._remove_condyle_circle_observers)
        if hasattr(self, "_compare_watch_scene"):
            step("compare view", lambda: self._compare_watch_scene(False))   # else the old widget keeps re-assigning 3D views
        step("landmark observers", remove_landmark_observers)
        step("scene observers", remove_scene_observers)
        step("fine shift observers", self._remove_fine_shift_observers)
        step("pin picker", self._remove_pin_picker)
        step("widget observers", self._release_widget_observers)
        step("lasso", self._stop_lasso)
        step("guide edit", self._stop_guide_edit)
        # module reload: the old landmark objects must stop listening to the (still existing)
        # landmark node - otherwise e.g. an old sphere landmark draws its sphere on a new point
        for panel in (getattr(self, "left_panel", None), getattr(self, "right_panel", None)):
            for landmark in getattr(panel, "landmarks", []) or []:
                try:
                    landmark.stop_interaction()
                    node = landmark._markups_node
                    for tag in list(getattr(landmark, "_private_observers", [])):
                        if node is not None:
                            node.RemoveObserver(tag)
                    landmark._private_observers = []
                    if hasattr(landmark, "_remove_handle_observer"):
                        landmark._remove_handle_observer()
                    landmark.change_callbacks = []
                except Exception:
                    logging.exception("Doggybone: landmark clean-up failed (continuing)")
        for name in ("Doggybone sphere preview", "Doggybone sphere radius"):
            node = slicer.mrmlScene.GetFirstNodeByName(name)
            if node is not None:
                step(name, lambda node=node: slicer.mrmlScene.RemoveNode(node))

    def _reload_and_enter(self):
        """Rebuild the module for the new scene and ENTER the new widget: Slicer does not call enter()
        again after the reload, so no measurement would be active and no landmark could be placed."""
        slicer.util.reloadScriptedModule(self.moduleName)
        module = getattr(slicer.modules, self.moduleName.lower(), None)
        widget = module.widgetRepresentation().self() if module is not None else None
        if widget is not None and widget is not self and slicer.util.selectedModule() == self.moduleName:
            qt.QTimer.singleShot(0, widget.enter)

    def _register_lib_providers(self):
        """The lib modules (landmark_logic, measurement_logic) are shared with the fore-limb module, which
        subclasses this widget: their module-level providers must point at the widget that is SHOWN, not
        at whichever widget ran setup() last - so they are (re-)registered in setup() and enter()."""
        from DoggyboneLib import measurement_logic as _ml
        landmark_logic.set_bone_threshold(self.threshold_lower.value)
        # diaphysis centres (CentroidLandmark) are taken from the bone segmentation's surface
        landmark_logic.set_bone_surface_provider(self._get_bone_polydata)
        # the CT this widget segmented (the other limb module may have segmented the same scene: keep that)
        if getattr(self, "_bone_volume_node", None) is not None:
            landmark_logic.set_bone_volume(self._bone_volume_node)
        _ml.set_aldfa_target_provider(self._femur_wedge_target)

    def _reload_and_enter(self):
        """Rebuild the module for the new scene and ENTER the new widget: Slicer does not call enter()
        again after the reload, so no measurement would be active and no landmark could be placed."""
        slicer.util.reloadScriptedModule(self.moduleName)
        module = getattr(slicer.modules, self.moduleName.lower(), None)
        widget = module.widgetRepresentation().self() if module is not None else None
        if widget is not None and widget is not self and slicer.util.selectedModule() == self.moduleName:
            qt.QTimer.singleShot(0, widget.enter)

    def enter(self):
        # Called by Slicer whenever the user switches to this module's tab. Also call the base
        # class's own enter(), if it defines one, in case Slicer's module-switching machinery
        # relies on it.
        if hasattr(ScriptedLoadableModuleWidget, "enter"):
            ScriptedLoadableModuleWidget.enter(self)
        self._redraw_module_panel()
        if getattr(self, "_reload_on_enter", False):           # scene was closed / loaded meanwhile
            self._reload_on_enter = False
            qt.QTimer.singleShot(0, self._reload_and_enter)
            return
        self._register_lib_providers()
        if getattr(self, "_placement_gate", None) is not None:
            landmark_logic.set_placement_gate(self._placement_gate)   # this module's measurements section decides
        self._current_panel().activate()
        self._schedule_condyle_circles()
        self._schedule_waist()
        self._ensure_landmark_observers()        # a new case / new landmark node is observed too
        self._schedule_values_refresh()          # current values / calculated corrections up to date
        self._install_pin_picker()               # reduction guide: click a pin to select / move it
        self._sync_compare_with_osteotomy()      # compare views back if they were on and the osteotomy is open
        # The embedded clean-up editor observes the views while this module is shown, so its
        # effects also work when picked directly from its own effect buttons.
        editor = getattr(self, "_cleanup_editor_widget", None)
        if editor is not None:
            editor.setupViewObservations()

    def exit(self):
        # Called by Slicer whenever the user switches away to another module's tab.
        if hasattr(ScriptedLoadableModuleWidget, "exit"):
            ScriptedLoadableModuleWidget.exit(self)
        self._stop_lasso()
        self._stop_guide_edit()
        self._remove_pin_picker()
        self._stop_remove_bone()
        self._sync_compare_with_osteotomy(leaving=True)     # no two-view layout outside the module
        editor = getattr(self, "_cleanup_editor_widget", None)
        if editor is not None:
            editor.setActiveEffect(None)
            editor.removeViewObservations()
        self._current_panel().deactivate()

    def _stop_remove_bone(self):
        """'Remove bone (single click)' off - its 3D-view observer must never outlive the module tab / widget."""
        button = getattr(self, "remove_bone_button", None)
        if button is not None and button.checked:
            button.setChecked(False)                  # removes the observer (onRemoveBoneToggled)
        elif getattr(self, "_remove_bone_tag", None) is not None:
            try:
                (getattr(self, "_remove_bone_interactor", None)
                 or slicer.app.layoutManager().threeDWidget(0).threeDView().interactor()).RemoveObserver(
                    self._remove_bone_tag)
            except Exception:
                pass
            self._remove_bone_tag = None

    def _release_widget_observers(self):
        """Module reload / close: everything this widget instance observes on nodes that stay in the
        scene (gizmos, handles) or on the views is released - otherwise the OLD widget keeps reacting
        next to the new one (e.g. a pin or saw box moved twice)."""
        self._stop_remove_bone()
        timer = getattr(self, "_guide_refresh_timer", None)
        if timer is not None:
            timer.stop()                              # no delayed rebuild by the old widget
        try:
            self._remove_pin_gizmo()
        except Exception:
            pass
        # pin-row handles (one node per bone)
        self._release_pin_row_handle_observers()
        # saw-box gizmos
        for node_id, tag in list(getattr(self, "_saw_box_gizmo_tags", {}).values()):
            node = slicer.mrmlScene.GetNodeByID(node_id)
            if node is not None:
                try:
                    node.RemoveObserver(tag)
                except Exception:
                    pass
        self._saw_box_gizmo_tags = {}
        # embedded segment editor: stop observing views / segmentation
        editor = getattr(self, "_cleanup_editor_widget", None)
        if editor is not None:
            try:
                editor.setActiveEffect(None)
                editor.removeViewObservations()
                editor.setSegmentationNode(None)
            except Exception:
                pass

    def _femur_wedge_target(self):
        """aLDFA target of the femur in the planning (for the femur CORA measurement)."""
        if getattr(self, "_target_bone", None) == "Femur":
            return float(self.target_wedge_value.value)
        stored = getattr(self, "_targets_per_bone", {}).get("Femur")
        if stored:
            return float(stored[0])
        default = self.WEDGE_TARGET_DEFAULT.get("Femur")
        return float(default) if default is not None else measurement_logic.ALDFA_REFERENCE_DEG

    def _rotation_target_default(self, bone):
        """The bone's default torsion target; None in the bone config = no reference value known:
        start with the CURRENT measured value (no torsion correction until the vet enters a target,
        e.g. from the contralateral limb)."""
        default = self.ROTATION_TARGET_DEFAULT[bone]
        if default is not None:
            return default
        current = self._current_rotation_value(bone)
        return current if current is not None else 0.0

    def _current_rotation_value(self, bone):
        """The bone's current signed torsion on the planned (osteotomy) side; None while not measured."""
        try:
            side_box = getattr(self, "osteotomy_side", None)
            if side_box is not None:
                panel = self.left_panel if side_box.currentText.lower() == "left" else self.right_panel
            else:
                panel = self._current_panel()
            measurement = self._get_measurement_by_name(panel, self.ROTATION_MEASUREMENT_NAME[bone])
            if measurement is not None:
                ready, value, description = measurement()
                if ready:
                    return float(self._signed_rotation_value(bone, value, description))
        except Exception:
            logging.exception("Doggybone: torsion target default failed (continuing)")
        return None

    def _on_rotation_target_edited(self, value=None):
        if getattr(self, "_target_bone", None) is not None:
            edited = getattr(self, "_rotation_target_edited", set())
            edited.add(self._target_bone)
            self._rotation_target_edited = edited

    def _seed_rotation_target(self, bone):
        """No reference torsion in the bone config (None): until the vet enters a target, the target
        follows the CURRENT measured value (no torsion correction) - also once the landmarks are placed
        after the bone was selected (the default was then evaluated without a measurement)."""
        if self.ROTATION_TARGET_DEFAULT.get(bone) is not None:
            return
        if bone in getattr(self, "_rotation_target_edited", set()):
            return
        current = self._current_rotation_value(bone)
        if current is None or abs(float(self.target_rotation_value.value) - current) < 1e-6:
            return
        was_blocked = self.target_rotation_value.blockSignals(True)
        self.target_rotation_value.setValue(current)
        self.target_rotation_value.blockSignals(was_blocked)

    def _current_panel(self):
        return self.side_stack.currentWidget()

    def _on_side_changed(self, index):
        old_panel = self._current_panel()          # the stack still shows the PREVIOUS side here
        if old_panel is not self.side_stack.widget(index):
            old_panel.deactivate()
        self.side_stack.setCurrentIndex(index)
        self._current_panel().activate()
        self._schedule_condyle_circles()
        self._schedule_waist()
        self._ensure_landmark_observers()
        # measuring a leg whose side has nothing planned yet: the osteotomy side follows, so the
        # landmarks placed here feed the calculated corrections (the other side keeps its plan when
        # it already has landmarks - comparing with the contralateral leg does not switch the plan)
        side_osteo = getattr(self, "osteotomy_side", None)
        if side_osteo is not None and side_osteo.currentIndex != index:
            planned = self.left_panel if side_osteo.currentText == "Left" else self.right_panel
            node = slicer.mrmlScene.GetNodeByID(getattr(planned, "markup_node_id", "") or "")
            if node is None or node.GetNumberOfDefinedControlPoints() == 0:
                side_osteo.setCurrentIndex(index)
        self._schedule_values_refresh()

    def _sync_measurement_side(self, index):
        if hasattr(self, "side_selector") and self.side_selector.currentIndex != index:
            self.side_selector.setCurrentIndex(index)

    # --- side check (laterality) ------------------------------------------------------------------
    def _panel_for_side(self, side):
        return self.left_panel if side == "Left" else self.right_panel

    def _landmark_points(self, side):
        """{landmark name: RAS position} of the list of one side - the newest point per name wins,
        deleted landmarks ("<name> (deleted)") never match a name."""
        panel = self._panel_for_side(side)
        node = slicer.mrmlScene.GetNodeByID(getattr(panel, "markup_node_id", "") or "")
        points = {}
        if node is None:
            return points
        for i in range(node.GetNumberOfControlPoints()):
            if node.GetNthControlPointPositionStatus(i) != node.PositionDefined:
                continue
            position = [0.0, 0.0, 0.0]
            node.GetNthControlPointPositionWorld(i, position)
            points[node.GetNthControlPointLabel(i)] = np.array(position)
        return points

    def laterality_check(self, side):
        """Which limb do the landmarks in the 'side' list form? See laterality.detect()."""
        return laterality.detect(self._landmark_points(side))

    def _update_laterality_status(self):
        label = getattr(self, "laterality_label", None)
        if label is None or not hasattr(self, "side_selector"):
            return
        current = self.side_selector.currentText
        other = "Right" if current == "Left" else "Left"
        result, result_other = self.laterality_check(current), self.laterality_check(other)
        # status of the measurements section: landmarks placed on this side, then the side check
        panel = getattr(self, "left_panel" if current == "Left" else "right_panel", None)
        landmarks_all = list(getattr(panel, "landmarks", []) or [])
        placed = sum(1 for landmark in landmarks_all if landmark.placed)
        prefix = f"{current}: {placed} / {len(landmarks_all)} landmarks set.\n" if landmarks_all else ""
        button = self.laterality_move_button
        button.setVisible(False)
        if self._landmark_points(current):
            # manual transfer is always possible (wrong list chosen while placing)
            button.setText(f"Transfer to {other}...")
            button.setToolTip(f"Transfer the femur and / or tibia landmarks of the {current} list to the {other} "
                              f"list (swapped with landmarks of the same bone already there). Positions and sphere "
                              f"radii are kept. Osteotomy planes and guides are NOT moved.")
            button.setVisible(True)
        if not self.LATERALITY_SUPPORTED:          # no automatic side check for this limb (transfer stays)
            label.setText("")
            label.setVisible(False)
            return
        label.setToolTip(laterality.summary(result) or
                         "The side is computed from the femur landmarks (shaft midpoints + condyles) or the "
                         "tibia landmarks (axis points, condyles, cranial / caudal plateau point).")
        status = result["status"]
        if status == "incomplete":
            label.setStyleSheet("")
            label.setText(prefix + "Side check: waiting for the femur or tibia landmarks.")
            return
        label.setStyleSheet(STATUS_WARN_STYLE)
        if status == "uncertain":
            label.setText(prefix + "Side check: uncertain - " + "; ".join(result["messages"]))
        elif status in ("check", "conflict"):
            label.setText(prefix + "Side check: " + "; ".join(result["messages"]))
        elif result["side"] != current:
            label.setText(prefix + f"Side check: these landmarks form a {result['side'].upper()} limb, "
                          f"but they are in the {current} list.")
            has_other = bool(self._landmark_points(other))
            button.setText(f"Swap Left / Right" if has_other else f"Move to {result['side']}")
            button.setToolTip(f"Put these landmarks into the {result['side']} list"
                              + (f" (the landmarks of the {other} list go to the {current} list)" if has_other else "")
                              + ". Osteotomy planes and guides are NOT moved.")
            button.setVisible(True)
        elif result_other["status"] == "ok" and result_other["side"] == current:
            label.setText(prefix + f"Side check: BOTH lists form a {current.upper()} limb - the same leg measured twice, "
                          "or medial / lateral swapped in one list.")
        else:
            label.setStyleSheet(STATUS_OK_STYLE)
            label.setText(prefix + f"\u2713 Side check: the landmarks form a {current.lower()} limb.")

    def _landmark_bone(self, name):
        return self.BONES.for_landmark(name).name

    def onLateralityMove(self, bones=None):
        # transferred positions are kept as they are (percentage points do not follow head / condyles)
        with landmark_logic.follow_suspended():
            return self._laterality_move_now(bones)

    def _laterality_move_now(self, bones=None):
        """Transfer landmarks of the shown list to the other list - all, or only the femur / tibia ones.
        Landmarks of the same bone already in the other list are swapped back, nothing is lost."""
        current = self.side_selector.currentText
        other = "Right" if current == "Left" else "Left"
        source, target = self._panel_for_side(current), self._panel_for_side(other)

        def collect(panel):
            node = slicer.mrmlScene.GetNodeByID(panel.markup_node_id)
            names = {landmark.name for landmark in panel.landmarks}
            items = []
            if node is None:
                return items
            for i in range(node.GetNumberOfControlPoints()):
                name = node.GetNthControlPointLabel(i)
                if name not in names or node.GetNthControlPointPositionStatus(i) != node.PositionDefined:
                    continue
                position = [0.0, 0.0, 0.0]
                node.GetNthControlPointPositionWorld(i, position)
                items.append((name, position, node.GetAttribute(f"Doggybone.radius.{name}")))
            return items

        source_items, target_items = collect(source), collect(target)
        present = sorted({self._landmark_bone(name) for name, _p, _r in source_items})
        if not present:
            return
        if bones is None:
            box = qt.QMessageBox(slicer.util.mainWindow())
            box.setWindowTitle("Transfer landmarks")
            box.setIcon(qt.QMessageBox.Question)
            box.setText(f"Which landmarks of the {current} list belong to the {other} side?")
            box.setInformativeText(
                "Landmarks of the same bone already in the " + other + " list come back to the " + current +
                " list (swap). Osteotomy planes, corrections and guides stay with their side - check them afterwards.")
            choices = {}
            for bone in present:
                count = sum(1 for name, _p, _r in source_items if self._landmark_bone(name) == bone)
                choices[box.addButton(f"{bone} ({count})", qt.QMessageBox.AcceptRole)] = (bone,)
            if len(present) > 1:
                choices[box.addButton(f"All ({len(source_items)})", qt.QMessageBox.AcceptRole)] = tuple(present)
            box.addButton(qt.QMessageBox.Cancel)
            box.exec_()
            bones = choices.get(box.clickedButton())
            if not bones:
                return
        bones = set(bones)
        moving = [item for item in source_items if self._landmark_bone(item[0]) in bones]
        coming_back = [item for item in target_items if self._landmark_bone(item[0]) in bones]
        new_source = [item for item in source_items if self._landmark_bone(item[0]) not in bones] + coming_back
        new_target = [item for item in target_items if self._landmark_bone(item[0]) not in bones] + moving

        def place(panel, items):
            node = slicer.mrmlScene.GetNodeByID(panel.markup_node_id)
            if node is None:
                return
            for name, position, radius in items:
                index = node.AddControlPointWorld(vtk.vtkVector3d(*position))
                node.SetNthControlPointLabel(index, name)
                if radius:
                    node.SetAttribute(f"Doggybone.radius.{name}", radius)
            self._relink_existing_landmarks(panel)

        def set_enabled(panel, enabled):
            widget = panel.measurement_stack.currentWidget()
            if widget is None:
                return
            if enabled:
                widget.enable()
            else:
                widget.disable()

        try:
            source.clear_all_landmarks()
            target.clear_all_landmarks()
            # clear_all_landmarks re-enables the panels' measurements: no place mode while the points
            # are added, or an unplaced landmark's observers claim / relabel them
            set_enabled(source, False)
            set_enabled(target, False)
            place(source, new_source)
            place(target, new_target)
        finally:
            self.side_selector.setCurrentText(other)       # show the transferred landmarks
            # only the shown panel is active (the side change normally does this already)
            shown = self._current_panel()
            widget = shown.measurement_stack.currentWidget()
            if widget is not None and not getattr(widget, "enabled", False):
                shown.activate()
        self._schedule_values_refresh()
        slicer.util.showStatusMessage(
            f"{len(moving)} landmark(s) ({', '.join(sorted(bones))}) moved {current} -> {other}"
            + (f", {len(coming_back)} swapped back" if coming_back else "") + ".", 6000)

    def _on_osteotomy_bone_changed(self, index):
        bone = self.osteotomy_bone.currentText
        # Reset the target fields to this bone's default whenever the bone selection changes -
        # a target left over from the other bone (e.g. 90° carried over from Femur to Tibia)
        # would silently produce a wrong correction magnitude.
        # Targets are kept PER BONE: switching femur <-> tibia restores that bone's last targets
        # (first time: the bone's defaults) - never a value carried over from the other bone.
        stored = getattr(self, "_targets_per_bone", {})
        previous = getattr(self, "_target_bone", None)
        if previous is not None and previous != bone:
            stored[previous] = (float(self.target_wedge_value.value), float(self.target_rotation_value.value))
        self._targets_per_bone = stored
        self._target_bone = bone
        wedge, rotation = stored.get(bone, (self.WEDGE_TARGET_DEFAULT[bone], self._rotation_target_default(bone)))
        for box, value in ((self.target_wedge_value, wedge), (self.target_rotation_value, rotation)):
            was_blocked = box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(was_blocked)
        self._on_target_values_changed()
        config = self._bone_config(bone)
        form = getattr(self, "_osteotomy_form_layout", None)
        wedge_label = form.labelForField(self.target_wedge_value) if form is not None else None
        if wedge_label is not None:
            wedge_label.setText(config.wedge_target_label)
        self.target_wedge_value.setToolTip(config.wedge_target_tooltip)
        self._set_tibia_mode_visible(config.target_table)
        self._update_sagittal_box(bone, force=True)
        self._apply_bone_view()                          # the other bone's planning / corrected axes hidden
        self._update_plane_handle_interactivity()
        if hasattr(self, "_on_guide_bone_switched") and hasattr(self, "guide_status"):
            self._on_guide_bone_switched()

    def _update_sagittal_box(self, bone, force=False):
        """Sagittal field: TARGET of the bone's sagittal measurement, or a MANUAL correction angle.
        Reconfigured when the bone changes (force) or the mode changes (e.g. the femur metaphysis
        point was set / deleted); on a switch the field starts without a correction."""
        box = getattr(self, "femur_sagittal_value", None)
        form = getattr(self, "_osteotomy_form_layout", None)
        if box is None or form is None:
            return
        config = self._bone_config(bone)
        target_mode = bool(self._sagittal_target_mode(bone)) if hasattr(self, "_sagittal_target_mode") \
            else bool(config.sagittal_target_measurement)
        state = (bone, self.osteotomy_side.currentText.lower(), target_mode)
        if not force and getattr(self, "_sagittal_box_state", None) == state:
            return
        self._sagittal_box_state = state
        box.setVisible(config.sagittal_input)
        label = form.labelForField(box)
        if label is not None:
            label.setVisible(config.sagittal_input)
            femur = config.name == "Femur"
            label.setText(("Pro/Recurvatum Target" if femur else "Sagittal target") if target_mode
                          else ("Pro/Recurvatum (manual)" if femur else "Sagittal (manual)"))
        if target_mode:
            box.setRange(-45.0, 90.0)
            if config.name == "Femur":
                box.setToolTip(
                    "TARGET procurvatum after the correction: angle of the orange plane (condylar axis - metaphysis "
                    "point) to the femoral axis (+ = procurvatum, - = recurvatum; see aLDFA / Antetorsion). Starts at the current "
                    "value (no sagittal correction); frontal, sagittal and torsion are solved together. Without "
                    "the point 'Femur distal metaphysis' this field is a manual correction angle.")
            else:
                box.setToolTip(
                    "TARGET procurvatum between the partial axes after the correction (+ = procurvatum, "
                    "0 = partial axes parallel, - = recurvatum). Starts at the current value (no sagittal "
                    "correction); frontal, sagittal and torsion are solved together on the moved landmarks.")
            current = self._current_sagittal_value(self.osteotomy_side.currentText.lower(), bone) \
                if hasattr(self, "_current_sagittal_value") else None
            was_blocked = box.blockSignals(True)
            box.setValue(round(current, 1) if current is not None else 0.0)
            box.blockSignals(was_blocked)
        else:
            box.setRange(-45.0, 45.0)
            box.setToolTip(
                "Manual sagittal correction of the femur (no measurement needed), about the medio-lateral axis "
                "at the cut. + corrects a PROCURVATUM (the far end of the moving fragment goes cranially), "
                "- corrects a RECURVATUM. Combined with the varus/valgus and torsion correction; the frontal and "
                "torsion values are re-solved so their targets are still met.")
            was_blocked = box.blockSignals(True)
            box.setValue(0.0)
            box.blockSignals(was_blocked)
        # calculated correction: the sagittal part ('Pro/Recurvatum'; the tibia keeps its TPA row)
        calc = getattr(self, "calculated_sagittal", None)
        calc_label = form.labelForField(calc) if calc is not None else None
        if calc is not None and not config.target_table:
            calc.setVisible(config.sagittal_input)
            calc.setSuffix(" \N{DEGREE SIGN}")
            calc.setToolTip("Sagittal part of the correction: current - target pro/recurvatum (target mode) or "
                            "the manual angle; + = procurvatum reduced.")
            if calc_label is not None:
                calc_label.setVisible(config.sagittal_input)
                calc_label.setText("Pro/Recurvatum")
        elif calc_label is not None:
            calc_label.setText("Sagittal (TPA)")

    def _on_technique_changed(self):
        """Switched to CWO with two almost identical planes: recommend an OWO right away."""
        if not hasattr(self, "correction_status") or not hasattr(self, "_cwo_wedge_advice"):
            return
        side = self.osteotomy_side.currentText.lower()
        advice = self._cwo_wedge_advice(side, self.osteotomy_bone.currentText)
        if advice:
            self.correction_status.setText(advice)

    def _on_master_plane_changed(self, index=None):
        # Selecting the master plane must never move either cutting plane.
        # The surgeon positions the master manually and explicitly presses the
        # create/recalculate button when the second plane should be derived.
        self._update_plane_handle_interactivity()


    def _update_actual_plane_angle(self, master_normal, second_normal):
        if not hasattr(self, "actual_plane_angle_label"):
            return
        a = osteotomy_logic.normalize(np.asarray(master_normal, dtype=float))
        b = osteotomy_logic.normalize(np.asarray(second_normal, dtype=float))
        dot = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
        angle = float(np.degrees(np.arccos(dot)))
        self.actual_plane_angle_label.setText(f"Master/SECOND angle: {angle:.2f} °")

    def _on_target_values_changed(self, value=None):
        """Refresh measured values, target-derived corrections and the derived plane.

        The UI deliberately accepts postoperative TARGET values only.  Delta angles are
        calculated internally and displayed read-only, so the surgeon never has to subtract
        current from target values by hand.
        """
        if not hasattr(self, "rotation_angle"):
            return
        side = self.osteotomy_side.currentText.lower()
        bone = self.osteotomy_bone.currentText
        panel = self.left_panel if side == "left" else self.right_panel
        self._seed_rotation_target(bone)                # no reference torsion: target = current value
        self._update_sagittal_box(bone)                 # target / manual can change with a landmark
        if self._bone_config(bone).target_table and hasattr(self, "_refresh_tibia_current"):
            self._refresh_tibia_current()

        current_parts = []
        wedge_measurement = self._get_measurement_by_name(panel, self.WEDGE_MEASUREMENT_NAME[bone])
        if wedge_measurement is not None:
            ready, current_wedge, wedge_description = wedge_measurement()
            if ready:
                wedge_delta = self.target_wedge_value.value - current_wedge
                self.calculated_wedge.setValue(wedge_delta)
                current_parts.append(f"{self.WEDGE_MEASUREMENT_NAME[bone]} {current_wedge:.1f}°")
            else:
                self.calculated_wedge.setValue(0.0)
        # femur with the metaphysis point: the distal planes and CORAs of the measurement, so the planned
        # correction can be read against them (frontal plane angle = the varus / valgus correction)
        cora_text = ""
        info = getattr(wedge_measurement, "cora_info", None) if wedge_measurement is not None else None
        if info and wedge_measurement()[0]:
            frontal = (f"Distal frontal plane (aLDFA {info['target']:.1f}°) to the femoral axis: "
                       f"{abs(info['frontal']):.1f}°")
            sagittal = (f"CORA sagittal (Pro/Recurvatum): {info['sagittal']:.1f}° - orange plane "
                        "(condylar axis - metaphysis point)")
            cora_text = "\n" + frontal + "\n" + sagittal
        calc = getattr(self, "calculated_sagittal", None)
        config = self._bone_config(bone)
        if calc is not None and config.sagittal_input and not config.target_table:
            if self._sagittal_target_mode(bone):
                current_sagittal = self._current_sagittal_value(side, bone)
                calc.setValue((round(current_sagittal, 1) - float(self.femur_sagittal_value.value))
                              if current_sagittal is not None else 0.0)
            else:
                calc.setValue(float(self.femur_sagittal_value.value))

        ok, delta, rotation_message = self._calculated_rotation_delta(side, bone)
        if ok:
            self.rotation_angle.setValue(delta)
            # rotation_message already contains the signed current value. Keep the compact
            # current-anatomy line readable by extracting the first clause.
            current_parts.append(rotation_message.split(", target")[0])
        else:
            self.rotation_angle.setValue(0.0)

        if hasattr(self, "current_values_label"):
            other_side = "right" if side == "left" else "left"
            other_panel = self.right_panel if side == "left" else self.left_panel
            other_wedge = self._get_measurement_by_name(other_panel, self.WEDGE_MEASUREMENT_NAME[bone])
            other_ready = bool(other_wedge is not None and other_wedge()[0])
            # landmarks the wedge / rotation measurements still need, listed so a missing one is found fast
            missing = []
            for name in (self.WEDGE_MEASUREMENT_NAME[bone], self.ROTATION_MEASUREMENT_NAME[bone]):
                measurement = self._get_measurement_by_name(panel, name)
                for landmark in (measurement.get_landmarks() if measurement is not None else []):
                    if not landmark.placed and landmark.name not in missing \
                            and landmark.name not in getattr(measurement, "OPTIONAL_LANDMARKS", []):
                        missing.append(landmark.name)
            shown = missing[:8]
            missing_text = "".join(f"\n  • {name}" for name in shown) \
                + (f"\n  … and {len(missing) - len(shown)} more" if len(missing) > len(shown) else "")
            self.current_values_label.setText(
                " | ".join(current_parts) + cora_text + (f"\nMissing ({len(missing)}):{missing_text}" if missing else "")
                if current_parts else
                (f"No landmarks on the {side.upper()} side - they are placed on the {other_side.upper()} "
                 f"side. Set 'Side' to {other_side.capitalize()} (or measure the {side} leg)."
                 if other_ready else "Current anatomy: place the required landmarks"
                 + (f" - missing ({len(missing)}):{missing_text}" if missing else "")))
            self.current_values_label.setToolTip("Missing landmarks:\n" + "\n".join(missing) if missing else "")
            # same colour code as the measurement tool: green = measured, orange = landmarks missing
            self.current_values_label.setStyleSheet(
                OSTEOTOMY_VALUE_STYLE if current_parts and not missing else STATUS_WARN_STYLE)

        # Deliberately do NOT update cutting planes here. Target values only update
        # the displayed calculated corrections. Plane geometry changes exclusively
        # when the surgeon presses "Create/update SECOND plane from MASTER".

    def _calculated_rotation_delta(self, side, bone):
        """Return signed target-current torsion correction. Measurement axes define the angle;
        the physical correction is still executed about the anatomical shaft line.
        """
        panel = self.left_panel if side == "left" else self.right_panel
        name = self.ROTATION_MEASUREMENT_NAME[bone]
        measurement = self._get_measurement_by_name(panel, name)
        if measurement is None:
            return False, 0.0, f"Measurement '{name}' not found."
        ready, value, description = measurement()
        if not ready:
            return False, 0.0, f"Place the landmarks for '{name}' ({side}) first."
        # Convert the magnitude-only measurement into a signed anatomical value. Target values
        # are entered in the positive named direction (Antetorsion for femur; internal torsion for
        # tibia). This keeps the UI clinical while preserving a deterministic transform sign.
        current_signed = self._bone_config(bone).signed_rotation(value, description)
        target_signed = self.target_rotation_value.value
        return True, target_signed - current_signed, (
            f"{name}: current {current_signed:+.1f}°, target {target_signed:+.1f}°")

    def _update_plane_handle_interactivity(self, index=None):
        """Master plane: translation + rotation. Derived plane: translation only.

        This is the key safety rule of the new workflow. X/Y translation of the derived plane
        allows centering the cut in the bone; Z translation changes cut spacing/shortening. Its
        orientation cannot be changed manually, so target correction cannot be corrupted.
        """
        if not hasattr(self, "reference_plane_selector"):
            return
        side = self.osteotomy_side.currentText.lower()
        bone = self.osteotomy_bone.currentText
        master_is_distal = self.reference_plane_selector.currentText.startswith("Distal")
        for node_name, is_master in (
                (self._plane_node_name(side, bone), not master_is_distal),
                (self._distal_plane_node_name(side, bone), master_is_distal)):
            plane_node = slicer.mrmlScene.GetFirstNodeByName(node_name)
            if plane_node is None:
                continue
            display_node = plane_node.GetDisplayNode()
            if display_node is None:
                continue
            if hasattr(display_node, "SetHandlesInteractive"):
                display_node.SetHandlesInteractive(True)
            if hasattr(display_node, "SetTranslationHandleVisibility"):
                display_node.SetTranslationHandleVisibility(True)
            if hasattr(display_node, "SetRotationHandleVisibility"):
                display_node.SetRotationHandleVisibility(bool(is_master))

    def _apply_opacity(self, segmentation_node, opacity=None):
        display_node = segmentation_node.GetDisplayNode()
        if display_node is None:
            return
        if opacity is None:
            opacity = self.opacity_slider.value / 100.0
        # SetOpacity3D is the segmentation-specific API for 3D surface opacity; fall back to the
        # generic display node opacity if it's ever unavailable.
        if hasattr(display_node, "SetOpacity3D"):
            display_node.SetOpacity3D(opacity)
        else:
            display_node.SetOpacity(opacity)

    # --- ONE bone opacity for the whole module: the slider in every section shows and sets the
    # same value (bone segmentation and the preview fragments / corrected bone alike) -------------
    def _new_bone_opacity_slider(self):
        slider = qt.QSlider(qt.Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(100)
        slider.setValue(int(getattr(self, "opacity_slider", None).value) if getattr(self, "opacity_slider", None) else 70)
        slider.setToolTip(BONE_OPACITY_TIP)
        slider.valueChanged.connect(self._set_bone_opacity)
        return slider

    def _bone_opacity_sliders(self):
        return [s for s in (getattr(self, name, None) for name in
                ("opacity_slider", "measurement_opacity_slider", "segment_opacity_slider", "guide_opacity_slider"))
                if s is not None]

    def _set_bone_opacity(self, value):
        value = int(value)
        for slider in self._bone_opacity_sliders():
            if slider.value != value:
                was = slider.blockSignals(True)
                slider.setValue(value)
                slider.blockSignals(was)
        self.onOpacityChanged(value)                 # bone segmentation(s)
        if hasattr(self, "_apply_segment_opacity"):
            self._apply_segment_opacity()            # preview fragments + corrected bone
        # while a guide tool is active the bone is shown as the guide's own bone surface
        shown = getattr(self, "_guide_shown_surface", None)
        surface = slicer.mrmlScene.GetNodeByID(shown) if shown else None
        if surface is not None and surface.GetDisplayNode() is not None:
            surface.GetDisplayNode().SetOpacity(value / 100.0)

    def _landmark_labels_hidden(self):
        box = getattr(self, "show_landmark_labels", None)
        return (not bool(box.checked)) if box is not None else False

    def _apply_landmark_label_visibility(self):
        """Landmark names (original landmarks of both sides and the corrected landmarks) on / off
        according to 'Show all landmark descriptions'."""
        show = not self._landmark_labels_hidden()
        # measuring (original dataset): the names of the original landmarks are always shown - they are
        # needed to place / check the points; the checkbox applies to the osteotomy views
        measuring = getattr(self, "_original_view_active", False)
        if not measuring and hasattr(self, "_measurements_collapsible") and hasattr(self, "_osteotomy_collapsible"):
            measuring = (not self._measurements_collapsible.collapsed) and self._osteotomy_collapsible.collapsed
        show_original = show or measuring
        nodes = []
        for panel in (getattr(self, "left_panel", None), getattr(self, "right_panel", None)):
            if panel is not None and getattr(panel, "markup_node_id", None):
                nodes.append((slicer.mrmlScene.GetNodeByID(panel.markup_node_id), show_original))
            box = getattr(panel, "show_labels_checkbox", None)
            if box is not None and bool(box.checked) != show_original:   # the measurement panel shows the same state
                was = box.blockSignals(True)
                box.setChecked(show_original)
                box.blockSignals(was)
        nodes += [(n, show) for n in slicer.util.getNodesByClass("vtkMRMLMarkupsFiducialNode")
                  if (n.GetName() or "").startswith("Doggybone") and (n.GetName() or "").endswith("corrected landmarks")]
        for node, visible in nodes:
            display = node.GetDisplayNode() if node is not None else None
            if display is not None:
                display.SetPointLabelsVisibility(visible)

    CUTTING_PLANE_SUFFIXES = (" proximal plane", " distal plane", " proximal plane L marker", " proximal plane M marker",
                              " distal plane L marker", " distal plane M marker", " L marker", " M marker")

    def _cutting_plane_nodes(self):
        """The cutting planes and their L / M markers (both sides, both bones) - not the gizmos
        (fine shift, pins, saw boxes), which are plane nodes too."""
        nodes = []
        for node in slicer.util.getNodesByClass("vtkMRMLMarkupsNode"):
            name = node.GetName() or ""
            if name.startswith("Doggybone") and name.endswith(self.CUTTING_PLANE_SUFFIXES) \
                    and node.GetDisplayNode() is not None:
                nodes.append(node)
        return nodes

    def _apply_cutting_plane_visibility(self):
        """Cutting planes on / off according to 'Show cutting planes'."""
        box = getattr(self, "show_cutting_planes", None)
        show = bool(box.checked) if box is not None else True
        for node in self._cutting_plane_nodes():
            node.GetDisplayNode().SetVisibility(show)

    def onHideAnnotationsToggled(self, hide):
        """Called automatically: the cutting planes are hidden when a correction preview is shown
        ('Show cutting planes' unticked) and come back as they were when it is removed."""
        box = getattr(self, "show_cutting_planes", None)
        if box is None:
            return
        if hide:
            if getattr(self, "_planes_before_preview", None) is None:
                self._planes_before_preview = bool(box.checked)
            box.setChecked(False)
            self._apply_cutting_plane_visibility()
            return
        before = getattr(self, "_planes_before_preview", None)
        self._planes_before_preview = None
        if before is not None:
            box.setChecked(before)
        self._apply_cutting_plane_visibility()          # the planes always follow the checkbox afterwards

    def onAlignSliceViews(self):
        choice = self.view_align_selector.currentText
        layout_manager = slicer.app.layoutManager()
        slice_nodes = {name: layout_manager.sliceWidget(name).mrmlSliceNode()
                       for name in ("Red", "Green", "Yellow") if layout_manager.sliceWidget(name) is not None}
        if choice == "Scanner":
            for name, node in slice_nodes.items():
                {"Red": node.SetOrientationToAxial, "Green": node.SetOrientationToCoronal,
                 "Yellow": node.SetOrientationToSagittal}[name]()
            return
        bone = self.BONES.for_text(choice).name
        side = self.side_selector.currentText.lower()
        origin, shaft, error = self._get_anatomical_axis(side, bone)
        if error:
            slicer.util.showStatusMessage(f"Slice alignment: {error}", 5000)
            self.view_align_selector.setToolTip(f"Not aligned: {error}")
            return
        shaft = osteotomy_logic.normalize(np.asarray(shaft, dtype=float))     # proximal -> distal
        ml_vector = self._get_ml_vector(side, bone)
        if ml_vector is None or np.linalg.norm(ml_vector) < 1e-6:
            ml_vector = np.array([1.0, 0.0, 0.0])                            # rotation unknown yet
        ml = np.asarray(ml_vector, dtype=float) - float(np.dot(ml_vector, shaft)) * shaft
        if np.linalg.norm(ml) < 1e-6:
            ml = np.array([0.0, 1.0, 0.0]) - shaft[1] * shaft
        ml = osteotomy_logic.normalize(ml)                                     # medial -> lateral
        if side == "right":
            ml = -ml                                                           # patient left = screen right
        up = -shaft                                                            # proximal
        ap = osteotomy_logic.normalize(np.cross(ml, up))                       # cranial
        # centre: on the shaft line, at the level of the crosshair (so 'Update' keeps the level you
        # scrolled to), limited to the bone between the two joints
        crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
        level = 0.0
        if crosshair is not None:
            level = float(np.dot(np.array(crosshair.GetCrosshairRAS(), dtype=float) - origin, shaft))
        panel = self.left_panel if side == "left" else self.right_panel
        ends = [float(np.dot(np.asarray(l.get_position(), dtype=float) - origin, shaft))
                for l in panel.landmarks if l.placed]
        if ends:
            level = min(max(level, min(ends)), max(ends))
        centre = np.asarray(origin, dtype=float) + level * shaft
        # (normal, screen-right); screen-up = normal x screen-right. As in Slicer's standard views:
        # red  - screen up = cranial, right = patient left; green - up = proximal, right = patient
        # left; yellow - up = proximal, cranial on the left
        frames = {"Red": (-up, ml), "Green": (ap, ml), "Yellow": (ml, -ap)}
        for name, (normal, transverse) in frames.items():
            node = slice_nodes.get(name)
            if node is None:
                continue
            node.SetSliceToRASByNTP(*[float(v) for v in normal], *[float(v) for v in transverse],
                                    *[float(v) for v in centre], 0)
        if crosshair is not None:
            crosshair.SetCrosshairRAS(*[float(v) for v in centre])
        self.view_align_selector.setToolTip(
            f"Aligned to the {side} {bone.lower()}: red perpendicular to the shaft, green frontal, "
            "yellow sagittal. Scroll the red view to move along the bone.")
        slicer.util.showStatusMessage(f"Slice views aligned to the {side} {bone.lower()}.", 4000)

    def onOpacityChanged(self, value):
        opacity = value / 100.0
        # Apply to every segmentation currently in the scene, not just the one this module
        # creates, so segmentations built separately (e.g. in Segment Editor) are covered too.
        for segmentation_node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
            self._apply_opacity(segmentation_node, opacity)

    # ------------------------------------------------------------------
    # Landmark lists: reuse + re-link
    # ------------------------------------------------------------------
    @staticmethod
    def _get_or_create_fiducial_node(name):
        nodes = [n for n in slicer.util.getNodesByClass("vtkMRMLMarkupsFiducialNode") if n.GetName() == name]
        if not nodes:
            return slicer.modules.markups.logic().AddNewFiducialNode(name)

        def live_points(node):
            return sum(1 for i in range(node.GetNumberOfControlPoints())
                       if not node.GetNthControlPointLabel(i).endswith("(deleted)"))

        keep = max(nodes, key=live_points)
        for node in nodes:
            if node is not keep:
                slicer.mrmlScene.RemoveNode(node)
        return keep.GetID()

    @staticmethod
    def _relink_existing_landmarks(panel):
        '''Re-link landmarks to points already in the panel's list, matched by label; the newest
        point wins. Visibility is NOT used: the module hides all points whenever it is left.
        Deleted landmarks are relabelled "<name> (deleted)" (see SimpleLandmark.delete), so they
        never match.'''
        node = slicer.mrmlScene.GetNodeByID(panel.markup_node_id)
        if node is None or node.GetNumberOfControlPoints() == 0:
            return 0
        by_name = {landmark.name: landmark for landmark in panel.landmarks}
        linked = []
        for i in reversed(range(node.GetNumberOfControlPoints())):
            label = node.GetNthControlPointLabel(i)
            landmark = by_name.get(landmarks.current_landmark_name(label))
            if landmark is None or landmark.placed:
                continue
            if label != landmark.name:                  # saved with an earlier landmark name
                node.SetNthControlPointLabel(i, landmark.name)
            landmark._id = i
            landmark.placed = True
            node.SetNthControlPointLocked(i, not getattr(landmark, "always_movable", False))
            radius_text = node.GetAttribute(f"Doggybone.radius.{landmark.name}")
            if radius_text and hasattr(landmark, "radius"):
                try:
                    landmark.radius = float(radius_text)
                except ValueError:
                    pass
            linked.append(landmark)
        # Radius spinboxes were built before re-linking - bring them in line.
        for index in range(panel.measurement_stack.count):
            measurement_widget = panel.measurement_stack.widget(index)
            stack = getattr(measurement_widget, "landmark_stack", None)
            if stack is None:
                continue
            for j in range(stack.count):
                landmark_widget = stack.widget(j)
                spinbox = getattr(landmark_widget, "radius_spinbox", None)
                if spinbox is not None and hasattr(landmark_widget.landmark, "radius"):
                    was_blocked = spinbox.blockSignals(True)
                    spinbox.setValue(landmark_widget.landmark.radius)
                    spinbox.blockSignals(was_blocked)
        # re-linking a saved scene must not move the percentage points (femur midpoint 33 % / 50 %):
        # they follow the head / condyles only when those are changed by hand
        with landmark_logic.follow_suspended():
            for landmark in linked:
                for callback in landmark.change_callbacks:
                    callback()
        return len(linked)






    def onApplySegmentation(self):
        self.segmentation_status.setText("working...")

        # Get volume data (label maps are scalar volumes too - not a CT)
        volume_nodes = [n for n in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
                        if not n.IsA("vtkMRMLLabelMapVolumeNode")]
        if len(volume_nodes) == 0:
            self.segmentation_status.setText("No data found")
            return
        if len(volume_nodes) > 1:
            self.segmentation_status.setText("Multiple volumes found. Only one volume is supported currently.")
            return
        volume_node = volume_nodes[0]
        self._bone_volume_node = volume_node
        landmark_logic.set_bone_volume(volume_node)

        # Create segmentation
        segmentation_node = slicer.mrmlScene.GetFirstNodeByName(self.SEGMENTATION_NODE_NAME)
        if segmentation_node is not None:
            slicer.mrmlScene.RemoveNode(segmentation_node)
        # normal scene-generated ID (an ID with spaces breaks node references in saved scenes)
        segmentation_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", self.SEGMENTATION_NODE_NAME)
        segmentation_node.CreateDefaultDisplayNodes() # only needed for display
        segmentation_node.SetReferenceImageGeometryParameterFromVolumeNode(volume_node)
        segmentation_node.SetName(self.SEGMENTATION_NODE_NAME)
        segment_id = segmentation_node.GetSegmentation().AddEmptySegment("Bones")

        # Create segment editor to get access to effects
        segment_editor_widget = slicer.qMRMLSegmentEditorWidget()
        segment_editor_widget.setMRMLScene(slicer.mrmlScene)
        segment_editor_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
        try:
            segment_editor_widget.setMRMLSegmentEditorNode(segment_editor_node)
            segment_editor_widget.setSegmentationNode(segmentation_node)
            segment_editor_widget.setCurrentSegmentID(segment_id)
            if hasattr(segment_editor_widget, "setSourceVolumeNode"):
                segment_editor_widget.setSourceVolumeNode(volume_node)
            else:
                segment_editor_widget.setMasterVolumeNode(volume_node)

            # Thresholding
            segment_editor_widget.setActiveEffectByName("Threshold")
            effect = segment_editor_widget.activeEffect()
            effect.setParameter("MinimumThreshold", f"{self.threshold_lower.value}")
            effect.setParameter("MaximumThreshold", f"{self.threshold_upper.value}")
            effect.self().onApply()
        finally:
            # Clean up (also when thresholding failed: no orphaned editor node in the scene)
            segment_editor_widget = None
            slicer.mrmlScene.RemoveNode(segment_editor_node)

        # Smoothing
        segmentation_node.GetSegmentation().SetConversionParameter("Smoothing factor",f"{self.smoothing.value}")

        # Make segmentation results visible in 3D
        segmentation_node.CreateClosedSurfaceRepresentation()

        # Center the 3d View on the scene
        layout_manager = slicer.app.layoutManager()
        three_d_Widget = main_3d_widget()
        three_d_view = three_d_Widget.threeDView()
        three_d_view.resetFocalPoint()

        # Make segmentation invisible in sliced and set colors
        segmentation_node.GetDisplayNode().SetAllSegmentsVisibility2DOutline(False)
        segmentation_node.GetDisplayNode().SetAllSegmentsVisibility2DFill(False)
        segmentation_node.GetSegmentation().GetSegment(segment_id).SetColor(241/255, 241/255, 145/255)
        self.onOpacityChanged(self.opacity_slider.value)

        self._stop_lasso()
        self._ensure_cleanup_editor()
        self._bone_baseline = None   # a new segmentation starts a new clean-up
        self.segmentation_status.setText("ok")

class MeasurementsPanel(qt.QWidget):
    '''
    Panel containing one side's measurement UI (landmark stack of measurements). Embedded
    directly in the module's own sidebar via a side selector + stacked widget, so the whole
    module lives in a single page next to the 3D/slice views with no separate window at all.
    '''
    def __init__(self, side, markup_node_id, base_widget, landmark_set=None, measurement_set=None):
        # landmark_set / measurement_set: the limb's landmarks and measurement classes (default: hind limb)
        super().__init__()

        self.markup_node_id = markup_node_id
        self.base_widget = base_widget

        if side.lower() == 'left':
            self.side = 'left'
        elif side.lower() == 'right':
            self.side = 'right'
        else:
            raise ValueError(f"side should be eigher 'left' or 'right'. Found '{side}'.")

        self.import_landmarks_button = qt.QPushButton("Import")
        self.import_landmarks_button.setToolTip(f"Import {self.side} landmarks from a CSV file.")
        self.import_landmarks_button.clicked.connect(self._import_landmarks)
        self.import_landmarks_button.setDefault(False)
        self.import_landmarks_button.setAutoDefault(False)
        self.export_landmarks_button = qt.QPushButton("Export")
        self.export_landmarks_button.setToolTip(f"Export {self.side} landmarks to a CSV file.")
        self.export_landmarks_button.clicked.connect(self._export_landmarks)
        self.export_landmarks_button.setDefault(False)
        self.export_landmarks_button.setAutoDefault(False)
        self.export_measurements_button = qt.QPushButton("Export Results")
        self.export_measurements_button.setToolTip(f"Export {self.side} measurement results to a CSV file.")
        self.export_measurements_button.clicked.connect(self._export_measurements)
        self.export_measurements_button.setDefault(False)
        self.export_measurements_button.setAutoDefault(False)

        self.measurement_list = qt.QListWidget(self)
        self.measurement_stack = qt.QStackedWidget(self)
        self.measurement_list.currentRowChanged.connect(self._change_row)

        # Model nodes for visualizing fitted spheres (femur head / condyle centers), keyed by
        # sphere label (e.g. "femur head"). Created lazily the first time they're needed.
        self.sphere_nodes = {}
        self.spheres_visible = True

        # Model nodes for visualizing the axis lines compared in each measurement, keyed by
        # axis label (e.g. "Femoral shaft axis"). Colors are assigned by position (1st axis /
        # 2nd axis) from AXIS_PALETTE, consistently across every measurement.
        self.axis_nodes = {}
        self.axes_visible = True
        self.AXIS_PALETTE = [(0.15, 0.85, 0.95), (0.95, 0.35, 0.85), (0.95, 0.65, 0.15), (0.55, 0.85, 0.25),
                             (1.0, 0.25, 0.25), (0.35, 0.45, 1.0)]

        self.show_spheres_checkbox = qt.QCheckBox("Show fitted spheres")
        self.show_spheres_checkbox.setChecked(True)
        self.show_spheres_checkbox.setToolTip(
            "Show/hide the translucent spheres fitted to the femur head and condyles in the 3D view.")
        self.show_spheres_checkbox.toggled.connect(self._on_show_spheres_toggled)

        self.show_axes_checkbox = qt.QCheckBox("Show axis lines")
        self.show_axes_checkbox.setChecked(True)
        self.show_axes_checkbox.setToolTip(
            "Show/hide the colored lines for the two axes compared by the current measurement.")
        self.show_axes_checkbox.toggled.connect(self._on_show_axes_toggled)

        self.show_labels_checkbox = qt.QCheckBox("Show landmark labels")
        self.show_labels_checkbox.setChecked(True)
        self.show_labels_checkbox.setToolTip("Show/hide the text labels next to each landmark point in the 3D view.")
        self.show_labels_checkbox.toggled.connect(self._on_show_labels_toggled)

        self.delete_all_button = qt.QPushButton("Delete All")
        self.delete_all_button.setToolTip(f"Removes every placed {self.side} landmark so they can be re-placed from scratch.")
        self.delete_all_button.clicked.connect(self._delete_all_landmarks)
        self.delete_all_button.setDefault(False)
        self.delete_all_button.setAutoDefault(False)

        # Create deep-copy of all landmarks for this side
        self.landmarks = deepcopy(LANDMARKS if landmark_set is None else landmark_set)
        for landmark in self.landmarks:
            landmark.set_markups_node_id(self.markup_node_id)
        # percentage points (femur midpoint 33 % / 50 %): when head / condyles change, a note asks for
        # 'Update 33 % / 50 %' (placed together on that button - no live re-centring while dragging)
        by_name = {landmark.name: landmark for landmark in self.landmarks}
        fraction_points = [l for l in self.landmarks if getattr(l, "fraction", None) is not None]
        for landmark in fraction_points:
            landmark.fraction_group = [l for l in fraction_points if l.axis_from == landmark.axis_from]
        for landmark in self.landmarks:
            if getattr(landmark, "fraction", None) is None:
                continue
            for group in (landmark.axis_from or ()):
                for name in group:
                    if name in by_name:
                        by_name[name].add_change_callback(lambda lm=landmark: lm.follow_ends())

        # Create all measurements
        for measurement in (MEASUREMENTS if measurement_set is None else measurement_set):
            m = measurement()
            m.set_side(self.side)
            m.register_landmarks(self.landmarks)
            self.measurement_stack.addWidget(MeasurementWidget(m, self))
            self.measurement_list.addItem(getattr(m, "display_name", m.name))
            if getattr(m, "merged_into", None):
                self.measurement_list.setRowHidden(self.measurement_list.count - 1, True)
        
        self.measurement_list.setMaximumHeight(140)

        # 2x2 grid instead of a single row: a QHBoxLayout sums every button's minimum width
        # together, which was the main thing preventing the sidebar from being dragged narrower
        # than that sum. A grid only requires as much width as the single widest button.
        checkboxes_grid = qt.QGridLayout()
        checkboxes_grid.addWidget(self.show_spheres_checkbox, 0, 0)
        checkboxes_grid.addWidget(self.show_axes_checkbox, 0, 1)
        checkboxes_grid.addWidget(self.show_labels_checkbox, 1, 0)
        checkboxes_row_widget = qt.QWidget()
        checkboxes_row_widget.setLayout(checkboxes_grid)

        controls_layout = qt.QVBoxLayout()
        controls_layout.addWidget(self.measurement_list)
        controls_layout.addWidget(checkboxes_row_widget)
        controls_widget = qt.QWidget()
        controls_widget.setLayout(controls_layout)

        # Same reasoning as the checkboxes above: a 2x2 grid instead of one QHBoxLayout row, so
        # the sidebar's minimum width is set by the single widest button ("Export Results"), not
        # by the sum of all four.
        action_grid = qt.QGridLayout()
        buttons = [self.delete_all_button, self.import_landmarks_button,
                   self.export_landmarks_button, self.export_measurements_button]
        for index, button in enumerate(buttons):
            button.setMaximumHeight(24)
            action_grid.addWidget(button, index // 2, index % 2)
        action_row_widget = qt.QWidget()
        action_row_widget.setLayout(action_grid)

        layout = qt.QVBoxLayout()
        layout.addWidget(controls_widget)
        layout.addWidget(self.measurement_stack, 1)
        layout.addWidget(action_row_widget)

        self.setLayout(layout)

    def _export_landmarks(self):
        file_name = qt.QFileDialog.getSaveFileName(self, 'Export landmarks', '',"CSV File (*.csv)")
        if file_name == "": 
            return
        with open(file_name, 'w+', newline='') as csvfile:
            fieldnames = ['landmark name', 'x', 'y', 'z', 'radius']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter=';'
                                    if _csv_decimal() == "," else ",", quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            for landmark in self.landmarks:
                if landmark.placed:
                    position = landmark.get_position()
                    radius = getattr(landmark, "radius", None)
                    writer.writerow({"landmark name": landmark.name, 
                                     "x": _csv_number(position[0]), 
                                     "y": _csv_number(position[1]), 
                                     "z": _csv_number(position[2]),
                                     "radius": _csv_number(radius) if radius is not None else ""})


    def _import_landmarks(self):
        # imported positions are kept as they are (percentage points do not follow head / condyles)
        with landmark_logic.follow_suspended():
            self._import_landmarks_now()

    def _import_landmarks_now(self):
        file_name = qt.QFileDialog.getOpenFileName(self, 'Import landmarks', '',"CSV File (*.csv)")
        if file_name == "":
            return
        landmark_dict = {lm.name: lm for lm in self.landmarks}
        # the shown measurement must not be in place mode while importing: its unplaced landmark's
        # PointAdded / PointPositionDefined observers would claim / relabel the imported points
        current_widget = self.measurement_stack.currentWidget()
        if current_widget is not None:
            current_widget.disable()
        try:
            with open(file_name, 'r', newline='') as csvfile:
                reader = csv.DictReader(csvfile, delimiter=_csv_delimiter_for_file(csvfile),
                                        quoting=csv.QUOTE_MINIMAL)
                for row in reader:
                    try:
                        name = landmarks.current_landmark_name(row['landmark name'])
                        x = _csv_float(row['x'])
                        y = _csv_float(row['y'])
                        z = _csv_float(row['z'])
                    except Exception as e:
                        errorDisplay("Invalid file. Must contain columns: 'landmark name', 'x', 'y', 'z'")
                        return
                    if name not in landmark_dict.keys():
                        errorDisplay(f"Unknown landmark {name}")
                        return
                    landmark = landmark_dict[name]
                    landmark.define(x, y, z)
                    # Older exports won't have a "radius" column at all, and it's only meaningful
                    # for sphere landmarks - restore it only when both are present.
                    radius_text = row.get('radius') if hasattr(row, 'get') else None
                    if radius_text and hasattr(landmark, "set_radius"):
                        try:
                            landmark.set_radius(_csv_float(radius_text))
                        except ValueError:
                            pass
        finally:
            # re-enable = force update
            if current_widget is not None:
                current_widget.enable()

    def _export_measurements(self):
        file_name = qt.QFileDialog.getSaveFileName(self, 'Export measurements', '',"CSV File (*.csv)")
        if file_name == "":
            return

        with open(file_name, 'w+', newline='') as csvfile:
            fieldnames = ['measurement', 'value', 'description']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter=';'
                                    if _csv_decimal() == "," else ",", quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            for i in range(self.measurement_stack.count):
                measurement = self.measurement_stack.widget(i).measurement
                result_ready, result_value, result_string = measurement()
                if result_ready:
                    writer.writerow({"measurement": measurement.name, 
                                     "value": _csv_number(result_value), 
                                     "description": result_string})
                    for name, value, description in (measurement.export_rows()
                                                      if hasattr(measurement, "export_rows") else []):
                        writer.writerow({"measurement": name, "value": _csv_number(value),
                                         "description": description})
        

    def set_visible_measurements(self, names, active=True):
        """Show only the measurements named in `names` in the list (None or empty: all). If the
        current one is hidden, the first visible one becomes current - enabled only on the active
        panel (the other side's panel must not start placing landmarks)."""
        visible = []
        for i in range(self.measurement_stack.count):
            measurement = self.measurement_stack.widget(i).measurement
            name = measurement.name
            # measurements shown inside another one (metatarsal rotation in the tibial torsion) are not listed
            hidden = (bool(names) and name not in names) or bool(getattr(measurement, "merged_into", None))
            self.measurement_list.setRowHidden(i, hidden)
            if not hidden:
                visible.append(i)
        current = self.measurement_list.currentRow
        if not visible or current in visible:
            return
        if current == -1 and not active:                 # -1: activate() picks the first visible
            return
        if active:
            self.measurement_list.setCurrentRow(visible[0])          # -> _change_row (enable / disable)
        else:
            was_blocked = self.measurement_list.blockSignals(True)
            self.measurement_list.setCurrentRow(visible[0])
            self.measurement_list.blockSignals(was_blocked)
            self.measurement_stack.setCurrentIndex(visible[0])

    def _change_row(self, i):
        self.measurement_stack.currentWidget().disable()
        self.measurement_stack.setCurrentIndex(i)
        self.measurement_stack.currentWidget().enable()

    # Sphere visualization for fitted centers (femur head / condyles)
    SPHERE_COLORS = {
        "femur head": (0.9, 0.2, 0.2),
        "medial femur condyle": (0.2, 0.6, 0.9),
        "lateral femur condyle": (0.2, 0.8, 0.4),
    }

    def _sphere_node_name(self, label):
        return f"Doggybone {self.side} {label} sphere"

    def _on_show_spheres_toggled(self, checked):
        self.spheres_visible = bool(checked)
        if not self.spheres_visible:
            self.hide_all_spheres()
        else:
            # Re-show spheres for whichever measurement is currently active, if it's ready
            current_widget = self.measurement_stack.currentWidget()
            if current_widget is not None:
                current_widget.update_measurement()

    def _show_unless_original_hidden(self, node):
        """Make a sphere / axis node visible - unless the ORIGINAL overlay of this side is hidden right
        now (corrected preview / reduction guide): then it is only noted, and it comes back when the
        original overlay is restored."""
        store = getattr(self.base_widget, "__dict__", {}).get("_hidden_original_overlay", {})
        if self.side in store:
            store[self.side][node.GetID()] = True
            node.GetDisplayNode().SetVisibility(False)
            return
        node.GetDisplayNode().SetVisibility(True)

    @staticmethod
    def _model_node(cached, name):
        """The overlay model node: the cached one while it is still in the scene (the user may have
        deleted it), else the one of that name, else a new one (without display node - the caller
        creates it)."""
        if cached is not None and slicer.mrmlScene.IsNodePresent(cached):
            return cached
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
        return node

    def show_sphere(self, label, center, radius):
        marker = str(label).startswith("CORA")          # CORA marker: a point, not a fitted sphere
        if not self.spheres_visible and not marker:
            self.hide_sphere(label)
            return

        node = self._model_node(self.sphere_nodes.get(label), self._sphere_node_name(label))
        if node.GetDisplayNode() is None:
            node.CreateDefaultDisplayNodes()
            display_node = node.GetDisplayNode()
            color = self.SPHERE_COLORS.get(label, (0.8, 0.8, 0.2))
            display_node.SetColor(*color)
            display_node.SetOpacity(0.35)
            display_node.SetVisibility2D(True)          # circle in every slice view (MPR)
            display_node.SetSliceIntersectionThickness(2)
        self.sphere_nodes[label] = node

        sphere_source = vtk.vtkSphereSource()
        sphere_source.SetCenter(float(center[0]), float(center[1]), float(center[2]))
        sphere_source.SetRadius(max(float(radius), 0.01))
        sphere_source.SetThetaResolution(32)
        sphere_source.SetPhiResolution(32)
        sphere_source.Update()
        node.SetAndObservePolyData(sphere_source.GetOutputDataObject(0))
        node.GetDisplayNode().SetColor(*self.SPHERE_COLORS.get(label, (0.8, 0.8, 0.2)))   # also for older nodes
        if marker:                                       # opaque, red, always on top of the bone surface
            display_node = node.GetDisplayNode()
            display_node.SetColor(1.0, 0.15, 0.15)
            display_node.SetOpacity(1.0)
            display_node.SetSliceIntersectionThickness(3)
        self._show_unless_original_hidden(node)

    def hide_sphere(self, label):
        node = self.sphere_nodes.get(label)
        if node is not None and node.GetDisplayNode() is not None:
            node.GetDisplayNode().SetVisibility(False)

    def hide_all_spheres(self):
        for label in list(self.sphere_nodes.keys()):
            self.hide_sphere(label)

    def _on_show_axes_toggled(self, checked):
        self.axes_visible = bool(checked)
        if not self.axes_visible:
            self.hide_all_axes()
        else:
            current_widget = self.measurement_stack.currentWidget()
            if current_widget is not None:
                current_widget.update_measurement()

    def _axis_node_name(self, label):
        return f"Doggybone {self.side} {label} axis"

    def show_axis(self, label, start, end, color):
        if not self.axes_visible:
            self.hide_axis(label)
            return

        node = self._model_node(self.axis_nodes.get(label), self._axis_node_name(label))
        if node.GetDisplayNode() is None:
            node.CreateDefaultDisplayNodes()
            display_node = node.GetDisplayNode()
            display_node.SetVisibility2D(False)
        self.axis_nodes[label] = node

        line_source = vtk.vtkLineSource()
        line_source.SetPoint1(float(start[0]), float(start[1]), float(start[2]))
        line_source.SetPoint2(float(end[0]), float(end[1]), float(end[2]))
        tube_filter = vtk.vtkTubeFilter()
        tube_filter.SetInputConnection(line_source.GetOutputPort())
        tube_filter.SetRadius(float(getattr(self.base_widget, "AXIS_TUBE_RADIUS", 1.0)))
        tube_filter.SetNumberOfSides(12)
        tube_filter.Update()
        node.SetAndObservePolyData(tube_filter.GetOutputDataObject(0))
        node.GetDisplayNode().SetColor(*color)
        self._show_unless_original_hidden(node)

    PLANE_THICKNESS = 0.8      # mm - planes are drawn as slabs (thinner: was 1.5)

    def show_plane(self, label, corners, color, opacity=0.25):
        """Translucent rectangle (e.g. a frontal plane), kept with the axis nodes (shown / hidden with them)."""
        if not self.axes_visible:
            self.hide_axis(label)
            return
        node = self._model_node(self.axis_nodes.get(label), self._axis_node_name(label))
        if node.GetDisplayNode() is None:
            node.CreateDefaultDisplayNodes()
            node.GetDisplayNode().SetVisibility2D(False)
            node.GetDisplayNode().BackfaceCullingOff()
        self.axis_nodes[label] = node
        # a thin SLAB (PLANE_THICKNESS mm), not a flat polygon: still visible when seen edge-on, and it
        # cuts every slice view (MPR) as a band
        corners = [np.asarray(c, float) for c in corners]
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[1])
        normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        thickness = self.PLANE_THICKNESS
        points = vtk.vtkPoints()
        polygon = vtk.vtkPolygon()
        polygon.GetPointIds().SetNumberOfIds(len(corners))
        for i, c in enumerate(corners):
            q = c - 0.5 * thickness * normal
            points.InsertNextPoint(float(q[0]), float(q[1]), float(q[2]))
            polygon.GetPointIds().SetId(i, i)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(polygon)
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)
        extrude = vtk.vtkLinearExtrusionFilter()
        extrude.SetInputData(polydata)
        extrude.SetExtrusionTypeToVectorExtrusion()
        extrude.SetVector(float(normal[0]), float(normal[1]), float(normal[2]))
        extrude.SetScaleFactor(thickness)
        extrude.CappingOn()
        triangles = vtk.vtkTriangleFilter()
        triangles.SetInputConnection(extrude.GetOutputPort())
        triangles.Update()
        node.SetAndObservePolyData(triangles.GetOutput())
        display = node.GetDisplayNode()
        display.SetColor(*color)
        display.SetOpacity(max(opacity, 0.35))
        display.SetVisibility2D(True)
        display.SetSliceIntersectionThickness(2)
        self._show_unless_original_hidden(node)

    def hide_axis(self, label):
        node = self.axis_nodes.get(label)
        if node is not None and node.GetDisplayNode() is not None:
            node.GetDisplayNode().SetVisibility(False)

    def hide_all_axes(self):
        for label in list(self.axis_nodes.keys()):
            self.hide_axis(label)

    def _on_show_labels_toggled(self, checked):
        markups_node = slicer.mrmlScene.GetNodeByID(self.markup_node_id)
        if markups_node is None:
            return
        display_node = markups_node.GetDisplayNode()
        if display_node is None:
            return
        # Different Slicer versions expose this under different names; use whichever is available.
        if hasattr(display_node, "SetPointLabelsVisibility"):
            display_node.SetPointLabelsVisibility(bool(checked))
        elif hasattr(display_node, "SetTextVisibility"):
            display_node.SetTextVisibility(bool(checked))
        else:
            display_node.SetTextScale(1.0 if checked else 0.0)

    def _delete_all_landmarks(self):
        if qt.QMessageBox.question(self, "Delete all landmarks",
                                    f"Delete all placed {self.side} landmarks? This cannot be undone.",
                                    qt.QMessageBox.Yes | qt.QMessageBox.No) != qt.QMessageBox.Yes:
            return
        self.clear_all_landmarks()

    def clear_all_landmarks(self):
        """Remove every placed landmark of this side without asking (also used by the side check
        when the landmarks are moved to the other list)."""
        current_widget = self.measurement_stack.currentWidget()
        if current_widget is not None:
            current_widget.disable()

        # Belt-and-suspenders: hide every sphere/axis model node ever created for this side, not
        # just the ones belonging to the currently active measurement tab. Delete All should
        # leave nothing visible behind regardless of which tab happens to be open.
        self.hide_all_spheres()
        self.hide_all_axes()

        for landmark in self.landmarks:
            if hasattr(landmark, "_outline_visible"):
                landmark._outline_visible(False)        # cross-section contours of the diaphysis points
            landmark._id = None
            landmark.placed = False

        markups_node = slicer.mrmlScene.GetNodeByID(self.markup_node_id)
        if markups_node is not None:
            markups_node.RemoveAllControlPoints()
            for landmark in self.landmarks:
                markups_node.RemoveAttribute(f"Doggybone.radius.{landmark.name}")

        # Remove the corrected-landmark overlay (spheres/axes on the corrected bone) of this side.
        pattern = re.compile(rf"^doggybone {self.side.lower()} (\w+ )?corrected ")   # every bone's set
        for class_name in ("vtkMRMLModelNode", "vtkMRMLMarkupsFiducialNode"):
            for node in list(slicer.util.getNodesByClass(class_name)):
                if pattern.match((node.GetName() or "").lower()):
                    slicer.mrmlScene.RemoveNode(node)

        for index in range(self.measurement_stack.count):
            widget = self.measurement_stack.widget(index)
            try:
                widget.update_measurement()
            except Exception:
                pass

        if current_widget is not None:
            current_widget.enable()

        base = getattr(self, "base_widget", None)
        if base is not None and hasattr(base, "_on_target_values_changed"):
            try:
                base._on_target_values_changed()
            except Exception:
                pass

    def activate(self):
        if slicer.mrmlScene.GetNodeByID(self.markup_node_id) is None:
            # the landmark list was deleted with the scene - rebuild the module (new lists)
            if self.base_widget is not None and hasattr(self.base_widget, "_on_scene_reset"):
                self.base_widget._on_scene_reset()
            return
        selectionNode = slicer.app.applicationLogic().GetSelectionNode()
        selectionNode.SetReferenceActivePlaceNodeID(self.markup_node_id)

        # Auto-select first item
        if self.measurement_list.currentRow == -1 and self.measurement_list.count > 0:
            # setCurrentRow triggers currentRowChanged -> _change_row, which already calls
            # enable() on the newly-selected measurement - don't call it again below, or
            # start_interaction() runs twice without an intervening stop_interaction(),
            # registering duplicate observers.
            first = next((i for i in range(self.measurement_list.count)
                          if not self.measurement_list.isRowHidden(i)), 0)     # bone filter of the bar
            self.measurement_list.setCurrentRow(first)
        else:
            current_widget = self.measurement_stack.currentWidget()
            if current_widget is not None:
                current_widget.enable()

    def deactivate(self):
        self.measurement_stack.currentWidget().disable()
        self.hide_all_spheres()
        self.hide_all_axes()


class MeasurementWidget(qt.QWidget):
    '''
    Widget that displays the landmarks and results of a measurement
    '''
    def __init__(self, measurement, dialog):
        super().__init__()

        self.measurement = measurement
        self.dialog = dialog
        self.enabled = False
        # handle of the blue CORA plane: placed where the plane meets the condylar axis when it is chosen
        for landmark in measurement.landmarks:
            if landmark.name == "Femur frontal plane point" and hasattr(landmark, "default_position"):
                landmark.default_position = (
                    lambda m=measurement: (m(), (getattr(m, "cora_info", None) or {}).get("frontal_handle"))[1])

        self.landmark_stack = qt.QStackedWidget(self)
        self.landmark_list = qt.QListWidget()
        self.next_landmark_button = qt.QPushButton("Next")
        self.prev_landmark_button = qt.QPushButton("Previous")
        self.delete_landmark_button = qt.QPushButton("Delete")
        self.delete_landmark_button.setToolTip("Delete the currently selected landmark so it can be placed again.")
        self.next_landmark_button.setDefault(True)
        self.next_landmark_button.setAutoDefault(False)
        self.prev_landmark_button.setDefault(False)
        self.prev_landmark_button.setAutoDefault(False)
        self.delete_landmark_button.setDefault(False)
        self.delete_landmark_button.setAutoDefault(False)

        self.landmark_group_box = qt.QGroupBox("Landmarks")
        self.landmark_list.setMaximumHeight(110)

        nav_row = qt.QHBoxLayout()
        nav_row.addWidget(self.prev_landmark_button)
        nav_row.addWidget(self.next_landmark_button)
        nav_row_widget = qt.QWidget()
        nav_row_widget.setLayout(nav_row)

        landmark_layout = qt.QVBoxLayout()
        landmark_layout.addWidget(self.landmark_list)
        landmark_layout.addWidget(nav_row_widget)
        landmark_layout.addWidget(self.delete_landmark_button)
        landmark_layout.addWidget(self.landmark_stack)
        self.landmark_group_box.setLayout(landmark_layout)

        self.name_label = qt.QLabel(f"<big>{getattr(self.measurement, 'display_name', self.measurement.name)}</big>")
        self.name_label.setWordWrap(True)
        self.description_label = qt.QLabel(self.measurement.description)
        self.description_label.setWordWrap(True)
        self.measurement_label = qt.QLabel(f"Not available")
        self.measurement_label.setWordWrap(True)
        self.axes_label = qt.QLabel("")
        self.axes_label.setWordWrap(True)
        _wrap_to_panel(self.name_label, self.description_label, self.measurement_label, self.axes_label)
        
        layout = qt.QFormLayout()
        layout.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        layout.addRow(self.name_label)
        layout.addRow("<b>Description</b>", self.description_label)
        layout.addRow("<b>Result</b>", self.measurement_label)
        layout.addRow("<b>Axes</b>", self.axes_label)
        layout.addRow(self.landmark_group_box)

        self.setLayout(layout)

        self.next_shortcut = qt.QShortcut(qt.QKeySequence('Return'), self)
        self.next_shortcut.activated.connect(self._next_row)
        self.next_shortcut.setContext(qt.Qt.ApplicationShortcut)

        self.prev_shortcut = qt.QShortcut(qt.QKeySequence('Shift+Return'), self)
        self.prev_shortcut.activated.connect(self._prev_row)
        self.prev_shortcut.setContext(qt.Qt.ApplicationShortcut)

        for landmark in self.measurement.get_landmarks():
            widget_cls = SphereLandmarkWidget if hasattr(landmark, "radius") else LandmarkWidget
            self.landmark_stack.addWidget(widget_cls(landmark))
            self.landmark_list.addItem(landmark.name)
            landmark.add_change_callback(self.update_measurement)
        # programs that build on points already placed in another program list only their own ones
        listed = getattr(self.measurement, "LISTED_LANDMARKS", None)
        if listed:
            for row, landmark in enumerate(self.measurement.get_landmarks()):
                self.landmark_list.setRowHidden(row, landmark.name not in listed)

        self.landmark_list.currentRowChanged.connect(self._change_row)
        # Clicking the (already) selected landmark resumes placing / editing it, e.g. after the
        # lasso or guide tools paused landmark placement.
        self.landmark_list.itemClicked.connect(lambda item: self._resume_current_landmark())
        self.next_landmark_button.clicked.connect(self._next_row)
        self.prev_landmark_button.clicked.connect(self._prev_row)
        self.delete_landmark_button.clicked.connect(self._delete_current_landmark)

        self.update_measurement()

    def enable(self):
        # Auto-select first item
        if self.landmark_list.currentRow == -1 and self.landmark_list.count > 0:
            first = next((r for r in range(self.landmark_list.count) if not self.landmark_list.isRowHidden(r)), 0)
            # Emit signal currentRowChanged
            self.landmark_list.setCurrentRow(first)

        for landmark in self.measurement.landmarks:
            landmark.show()
        
        current_landmark_widget = self.landmark_stack.currentWidget()
        current_landmark_widget.landmark.start_interaction()
                   
        self.next_shortcut.setEnabled(True)
        self.prev_shortcut.setEnabled(True)
        self.enabled = True

        self.update_measurement()
        
    def _resume_current_landmark(self):
        if not self.enabled:
            return
        current = self.landmark_stack.currentWidget()
        if current is not None:
            current.landmark.stop_interaction()       # no second set of observers (row change + click)
            current.landmark.start_interaction()

    def disable(self):
        for landmark in self.measurement.landmarks:
            landmark.stop_interaction()
            landmark.hide()
        self.next_shortcut.setEnabled(False)
        self.prev_shortcut.setEnabled(False)
        self.enabled = False
        for label in self.measurement.SPHERE_LABELS:
            self.dialog.hide_sphere(label)
        for label in self.measurement.AXIS_LABELS:
            self.dialog.hide_axis(label)
        for label in getattr(self.measurement, "PLANE_LABELS", []):
            self.dialog.hide_axis(label)

    def update_measurement(self):
        if self.enabled:
            try:
                result_ready, result_value, result_string = self.measurement()
                if result_ready:
                    lines = self.measurement.result_lines(result_value, result_string) \
                        if hasattr(self.measurement, "result_lines") else None
                    self.measurement_label.setText("<br>".join(lines) if lines else
                                                   f"{result_value:.2f}\N{DEGREE SIGN} {result_string}")
                    self.measurement_label.setStyleSheet(MEASUREMENT_VALUE_STYLE)
                    for label, (center, radius) in self.measurement.get_spheres().items():
                        self.dialog.show_sphere(label, center, radius)
                    axis_items = list(self.measurement.get_axes().items())
                    legend_parts = []
                    for i, (label, (start, end)) in enumerate(axis_items):
                        color = self.dialog.AXIS_PALETTE[i % len(self.dialog.AXIS_PALETTE)]
                        self.dialog.show_axis(label, start, end, color)
                        r, g, b = [int(round(c * 255)) for c in color]
                        legend_parts.append(f'<span style="color:rgb({r},{g},{b})">&#9632;</span> {label}')
                    planes = self.measurement.get_planes() if hasattr(self.measurement, "get_planes") else {}
                    plane_names = getattr(self.measurement, "PLANE_DISPLAY_NAMES", {})
                    for label, (corners, color) in planes.items():
                        self.dialog.show_plane(label, corners, color)
                        r, g, b = [int(round(c * 255)) for c in color]
                        legend_parts.append(f'<span style="color:rgb({r},{g},{b})">&#9632;</span> '
                                            f'{plane_names.get(label, label)}')
                    for label in getattr(self.measurement, "PLANE_LABELS", []):
                        if label not in planes:                  # e.g. only one distal point set now
                            self.dialog.hide_axis(label)
                    self.axes_label.setText("<br>".join(legend_parts))
                else:
                    for label in getattr(self.measurement, "PLANE_LABELS", []):
                        self.dialog.hide_axis(label)
                    self.measurement_label.setText(result_string)
                    self.measurement_label.setStyleSheet(STATUS_WARN_STYLE)
                    self.axes_label.setText("")
                    for label in self.measurement.SPHERE_LABELS:
                        self.dialog.hide_sphere(label)
                    # axes whose two landmarks are already placed are shown while measuring
                    placed = {l.name: l.get_position() for l in self.measurement.landmarks if l.placed}
                    partial = self.measurement.partial_axes(placed) if hasattr(self.measurement, "partial_axes") else {}
                    legend_parts = []
                    for i, label in enumerate(self.measurement.AXIS_LABELS):
                        if label in partial:
                            color = self.dialog.AXIS_PALETTE[i % len(self.dialog.AXIS_PALETTE)]
                            self.dialog.show_axis(label, partial[label][0], partial[label][1], color)
                            r, g, b = [int(round(c * 255)) for c in color]
                            legend_parts.append(f'<span style="color:rgb({r},{g},{b})">&#9632;</span> {label}')
                        else:
                            self.dialog.hide_axis(label)
                    self.axes_label.setText("<br>".join(legend_parts))
            except Exception as e:
                self.measurement_label.setText(f"Error executing measurement: {e}")
                self.measurement_label.setStyleSheet(STATUS_ERROR_STYLE)
                self.axes_label.setText("")
                for label in self.measurement.SPHERE_LABELS:
                    self.dialog.hide_sphere(label)
                for label in self.measurement.AXIS_LABELS:
                    self.dialog.hide_axis(label)

    # Internal callbacks
    def _next_row(self):
        row = self.landmark_list.currentRow + 1
        while row < self.landmark_list.count and self.landmark_list.isRowHidden(row):
            row += 1                                    # hidden rows (points of another program) are skipped
        if row < self.landmark_list.count:
            # Emit signal currentRowChanged
            self.landmark_list.setCurrentRow(row)

    def _prev_row(self):
        row = self.landmark_list.currentRow - 1
        while row >= 0 and self.landmark_list.isRowHidden(row):
            row -= 1
        if row >= 0:
            # Emit signal currentRowChanged
            self.landmark_list.setCurrentRow(row)

    def _change_row(self, i):
        old_landmark_widget = self.landmark_stack.currentWidget()
        old_landmark_widget.landmark.stop_interaction()
        self.landmark_stack.setCurrentIndex(i)
        new_landmark_widget = self.landmark_stack.currentWidget()
        new_landmark_widget.landmark.start_interaction()

    def _delete_current_landmark(self):
        """
        Delete one placed landmark per click: the selected one if it is placed, otherwise the
        most recently placed landmark of this measurement, otherwise the most recently placed
        landmark of this side. The control point is physically removed from the markups node
        and the indices of all later landmarks are shifted down, so the point list stays clean.
        """
        panel = self.dialog
        side_landmarks = list(getattr(panel, "landmarks", None) or self.measurement.get_landmarks())
        own = list(self.measurement.get_landmarks())
        placed = lambda seq: [l for l in seq if l.placed and l._id is not None]

        current_widget = self.landmark_stack.currentWidget()
        current = current_widget.landmark if current_widget is not None else None
        target = current if (current is not None and current.placed and current._id is not None) else None
        if target is None and placed(own):
            target = max(placed(own), key=lambda l: l._id)
        if target is None and placed(side_landmarks):
            target = max(placed(side_landmarks), key=lambda l: l._id)
        if target is None:
            # Nothing placed on this side: the visible points/labels may belong to the other side
            # (e.g. the side selector was switched after placing). Delete from there instead.
            base = getattr(panel, "base_widget", None)
            other = None
            if base is not None and not getattr(self, "_deleting_other_side", False):
                for candidate in (getattr(base, "left_panel", None), getattr(base, "right_panel", None)):
                    if candidate is not None and candidate is not panel:
                        other = candidate
            if other is not None and any(l.placed and l._id is not None for l in other.landmarks):
                other_widget = other.measurement_stack.currentWidget()
                if other_widget is not None:
                    other_widget._deleting_other_side = True
                    try:
                        other_widget._delete_current_landmark()
                    finally:
                        other_widget._deleting_other_side = False
                    if current is not None:
                        current.start_interaction()
                    return
            slicer.util.showStatusMessage(f"No placed landmarks left to delete.", 4000)
            return

        if current is not None:
            current.stop_interaction()
            current._private_observers = []
        target.stop_interaction()
        target._private_observers = []

        node = target._markups_node
        index = target._id
        if node is not None and 0 <= index < node.GetNumberOfControlPoints():
            node.RemoveNthControlPoint(index)
        for landmark in side_landmarks:
            if landmark is not target and landmark._id is not None and landmark._id > index:
                landmark._id -= 1
        target._id = None
        target.placed = False
        if node is not None and hasattr(target, "radius"):
            node.RemoveAttribute(f"Doggybone.radius.{target.name}")
        for callback in target.change_callbacks:
            try:
                callback()
            except Exception as exc:
                print(f"Doggybone: callback after delete failed: {exc}")

        remaining = len(placed(side_landmarks))
        slicer.util.showStatusMessage(f"Deleted '{target.name}' - {remaining} landmark(s) left on this side.", 4000)

        # Select the deleted landmark so the next click in the view places it again.
        if getattr(self, "_deleting_other_side", False):
            pass
        elif target in own:
            row = own.index(target)
            if self.landmark_list.currentRow == row:
                target.start_interaction()
            else:
                self.landmark_list.setCurrentRow(row)
        elif current is not None:
            current.start_interaction()

        base = getattr(panel, "base_widget", None)
        if base is not None and hasattr(base, "_on_target_values_changed"):
            try:
                base._on_target_values_changed()
            except Exception:
                pass

_PIXMAP_CACHE = {}


def _cached_pixmap(path):
    """(full pixmap, pixmap scaled to the panel width) of a landmark reference image - loaded and scaled
    ONCE per file: every measurement of both sides has its own landmark widgets (~100), and decoding
    the same large PNGs again for each of them made opening the module take several seconds."""
    entry = _PIXMAP_CACHE.get(path)
    if entry is None:
        pixmap = qt.QPixmap(path)
        if pixmap.isNull():
            raise ValueError(f"Could not load image from file '{path}'")
        scaled = pixmap.scaled(qt.QSize(ResizableImage.TARGET_WIDTH, 100000), qt.Qt.KeepAspectRatio,
                               qt.Qt.SmoothTransformation)
        entry = _PIXMAP_CACHE[path] = (pixmap, scaled)
    return entry


class LandmarkWidget(qt.QWidget):
    '''
    Info-box for landmarks
    '''
    def __init__(self, landmark):
        super(LandmarkWidget, self).__init__()

        self.landmark = landmark

        self.landmark_label = qt.QLabel(f"<big>{self.landmark.name}</big>")
        self.landmark_label.setWordWrap(True)
        self.description_label = qt.QLabel(self.landmark.description)
        self.description_label.setWordWrap(True)
        _wrap_to_panel(self.landmark_label, self.description_label)
        self.position_label = qt.QLabel("Position: not set")
        if self.landmark.image_path != "":
            path = osp.join(MODULE_PATH, self.landmark.image_path)
            pixmap, scaled = _cached_pixmap(path)
            self.image = ResizableImage(pixmap, scaled)
        else:
            self.image = None

        layout = qt.QVBoxLayout()
        layout.addWidget(self.landmark_label)
        layout.addWidget(self.description_label)
        layout.addWidget(self.position_label)
        self.centre_note = None
        if hasattr(self.landmark, "auto_centre"):
            # diaphysis centre: the point goes to the area centroid of the bone cross-section
            self.centre_checkbox = qt.QCheckBox("Centre in cross-section")
            self.centre_checkbox.setChecked(bool(self.landmark.auto_centre))
            self.centre_checkbox.setToolTip(
                "On: a click only gives the height - the point is set to the area centroid of the bone "
                "cross-section there (section perpendicular to the local bone axis, medullary canal "
                "included). Off: the point stays where it is clicked (snapped to bone).")
            self.centre_checkbox.toggled.connect(self._on_auto_centre_toggled)
            self.recentre_button = qt.QPushButton("Re-centre")
            self.recentre_button.setToolTip("Centre the point again at its current height (e.g. after dragging it).")
            self.recentre_button.clicked.connect(self._on_recentre)
            self.section_button = qt.QPushButton("Show section")
            self.section_button.setToolTip(
                "Turns the red slice view into the plane of the cross-section the centre was taken from: the "
                "yellow contour then lies on the CT (in the usual axial view it is cut only obliquely).")
            self.section_button.clicked.connect(self._on_show_section)
            row = qt.QHBoxLayout()
            row.addWidget(self.centre_checkbox, 1)
            row.addWidget(self.recentre_button)
            row.addWidget(self.section_button)
            if getattr(self.landmark, "fraction", None) is not None:
                self.fraction_button = qt.QPushButton("Update 33 % / 50 %")
                self.fraction_button.setToolTip(
                    "Sets both femur midpoints at 33 % and 50 % of the femoral length, measured from the "
                    "proximal end of the femoral head (head sphere) to the distal end of the condyles "
                    "(condyle spheres), each centred in its cross-section. Needs the femur head and both "
                    "condyle spheres. Press it again after changing the head or the condyles.")
                self.fraction_button.clicked.connect(self._on_place_at_fraction)
                row.addWidget(self.fraction_button)
            row_widget = qt.QWidget()
            row_widget.setLayout(row)
            row.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(row_widget)
            self.centre_note = qt.QLabel("")
            self.centre_note.setWordWrap(True)
            layout.addWidget(self.centre_note)
            if not hasattr(self.landmark, "note_callbacks"):
                self.landmark.note_callbacks = []
            self.landmark.note_callbacks.append(self._update_position_label)
        if self.image is not None:
            layout.addWidget(self.image)
            layout.setStretch(layout.count()-1, 1)
        self.setLayout(layout)

        self.landmark.add_change_callback(self._update_position_label)
        self._update_position_label()

    def _update_position_label(self):
        if self.landmark.placed:
            p = self.landmark.get_position()
            self.position_label.setText(f"Position: {p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f} mm")
        else:
            self.position_label.setText("Position: not set")
        if getattr(self, "centre_note", None) is not None:
            self.centre_note.setText(getattr(self.landmark, "note", "") if self.landmark.placed else "")

    def _on_auto_centre_toggled(self, checked):
        self.landmark.auto_centre = bool(checked)
        self.landmark._outline_visible(checked)          # the section contour only while centring

    def _on_recentre(self):
        if not self.landmark.placed:
            self.centre_note.setText("Place the point first.")
            return
        self.landmark.recentre()
        self._update_position_label()

    def _on_show_section(self):
        if not self.landmark.show_section_in_slice("Red"):
            self.centre_note.setText("No cross-section yet - place the point (centred) or press 'Re-centre'.")

    def _on_place_at_fraction(self):
        message = self.landmark.place_group()
        self._update_position_label()
        self.centre_note.setText(message)


class SphereLandmarkWidget(LandmarkWidget):
    '''
    Info-box for a SphereLandmark: adds a radius control on top of the usual position/description
    panel, so the user can place the center point and then manually grow/shrink the sphere (drawn
    live in the 3D view) until it visually matches the bone surface.
    '''
    def __init__(self, landmark):
        super().__init__(landmark)

        self.radius_spinbox = qt.QDoubleSpinBox()
        self.radius_spinbox.setRange(1.0, 100.0)
        self.radius_spinbox.setSingleStep(0.5)
        self.radius_spinbox.setSuffix(" mm")
        self.radius_spinbox.setValue(landmark.radius)
        self.radius_spinbox.setToolTip(
            "Adjust the sphere's radius in the 3D view until it best matches the condyle surface.")
        self.radius_spinbox.valueChanged.connect(self._on_radius_changed)

        # Put the radius spinbox on the same row as the position readout, instead of its own
        # separate row, for a more compact layout.
        insert_index = self.layout().indexOf(self.position_label)
        self.layout().removeWidget(self.position_label)

        position_radius_row = qt.QHBoxLayout()
        position_radius_row.addWidget(self.position_label, 1)
        position_radius_row.addWidget(qt.QLabel("Radius"))
        position_radius_row.addWidget(self.radius_spinbox)
        position_radius_row_widget = qt.QWidget()
        position_radius_row_widget.setLayout(position_radius_row)

        self.layout().insertWidget(insert_index, position_radius_row_widget)
        self.radius_spinbox.setToolTip(
            "Sphere radius. Easier: drag the orange 'r' point on the circle in a slice view (MPR) - the "
            "circle shows the sphere in every slice.")
        landmark.add_change_callback(self._sync_radius)

    def _sync_radius(self):
        if abs(self.radius_spinbox.value - float(self.landmark.radius)) > 1e-3:
            was = self.radius_spinbox.blockSignals(True)
            self.radius_spinbox.setValue(float(self.landmark.radius))
            self.radius_spinbox.blockSignals(was)

    def _on_radius_changed(self, value):
        self.landmark.set_radius(value)


class ResizableImage(qt.QLabel):
    """
    Widget that displays an image scaled once to a fixed target width, keeping aspect ratio.
    Deliberately not dynamically responsive to container resizing - trying to negotiate width via
    size policies and height-for-width proved unreliable across Slicer's Qt/stylesheet
    environment (repeatedly caused the sidebar to be forced wider than the screen). A fixed
    target width that comfortably fits Slicer's typical sidebar is far more robust. Click the
    image to view it larger in a popup.
    """
    TARGET_WIDTH = 260  # px - adjust here if it's still too wide/narrow for your sidebar
    POPUP_MAX_WIDTH = 900
    POPUP_MAX_HEIGHT = 700

    def __init__(self, pixmap, scaled=None) -> None:
        super().__init__()
        self.raw_pixmap = pixmap
        self.setPixmap(scaled if scaled is not None else self.raw_pixmap.scaled(
            qt.QSize(self.TARGET_WIDTH, 100000), qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation))
        self.setAlignment(qt.Qt.AlignCenter)
        self.setCursor(qt.Qt.PointingHandCursor)
        self.setToolTip("Click to view full size")
        self._popup = None

    def mousePressEvent(self, event):
        self._show_popup()
        event.accept()

    def _show_popup(self):
        # Reuse the existing popup (just bring it to front) instead of stacking up duplicates
        # if the image is clicked more than once.
        if self._popup is not None:
            self._popup.raise_()
            self._popup.activateWindow()
            return

        popup = qt.QDialog(self)
        # a tool window stays with Slicer - also when Slicer runs in macOS full screen (a plain
        # dialog opens on another Space there)
        popup.setWindowFlags(qt.Qt.Tool | qt.Qt.WindowTitleHint | qt.Qt.WindowCloseButtonHint)
        popup.setWindowTitle("Landmark reference image")

        pixmap = self.raw_pixmap
        if pixmap.width() > self.POPUP_MAX_WIDTH or pixmap.height() > self.POPUP_MAX_HEIGHT:
            pixmap = pixmap.scaled(qt.QSize(self.POPUP_MAX_WIDTH, self.POPUP_MAX_HEIGHT),
                                    qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation)

        image_label = qt.QLabel()
        image_label.setPixmap(pixmap)
        image_label.setAlignment(qt.Qt.AlignCenter)

        layout = qt.QVBoxLayout()
        layout.addWidget(image_label)
        popup.setLayout(layout)

        # Non-modal: lets the user keep it open while placing landmarks in the 3D view.
        popup.finished.connect(self._on_popup_closed)
        self._popup = popup
        popup.show()

    def _on_popup_closed(self):
        self._popup = None

#
# DoggyboneTest
#

class DoggyboneTest(ScriptedLoadableModuleTest):
    """Self-test of the module: Slicer's "Reload and Test" button and CTest (slicer_add_python_unittest).
    Works on an empty scene with synthetic landmarks and meshes - no patient data needed."""

    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_widget()
        self.setUp()
        self.test_measurement_labels()
        self.setUp()
        self.test_geometry_regression()
        self.setUp()
        self.test_split_axis_prediction()
        self.setUp()
        self.test_guide_export()
        self.setUp()
        self.test_landmark_goes_to_its_side()
        self.delayDisplay("Doggybone 3D: all tests passed")

    # --- helpers -----------------------------------------------------------------------------------
    def _widget(self):
        slicer.util.selectModule("Doggybone")
        slicer.app.processEvents()
        return slicer.modules.doggybone.widgetRepresentation().self()

    def _place_femur_landmarks(self, widget, side="right", lateral_z=8.0):
        """Synthetic straight femur along -z (proximal at the top): head, neck, 33 % / 50 % midpoints,
        condyles. lateral_z < 12 tilts the condylar axis (varus)."""
        panel = widget.right_panel if side == "right" else widget.left_panel
        node = slicer.mrmlScene.GetNodeByID(panel.markup_node_id)
        landmarks = {l.name: l for l in panel.landmarks}
        points = {"femur head": ((0, 0, 200), 10.0), "femur neck": ((4, 0, 188), None),
                  "Femur midpoint 33%": ((0, 0, 140), None), "Femur midpoint 50%": ((0, 0, 80), None),
                  "medial femur condyle": ((-12, 0, 12), 9.0), "lateral femur condyle": ((12, 0, lateral_z), 9.0)}
        for name, (position, radius) in points.items():
            landmark = landmarks[name]
            index = node.AddControlPoint(*position)
            node.SetNthControlPointLabel(index, name)
            landmark._id = index
            landmark.placed = True
            if radius is not None:
                landmark.radius = radius
        return panel

    @staticmethod
    def _remove_landmarks(panel):
        node = slicer.mrmlScene.GetNodeByID(panel.markup_node_id)
        if node is not None:
            node.RemoveAllControlPoints()
        for landmark in panel.landmarks:
            landmark.placed = False
            landmark._id = None

    # --- tests -------------------------------------------------------------------------------------
    def test_landmark_goes_to_its_side(self):
        """A landmark is placed into the list of the shown side, even if another list (the other side,
        a newly created markups node, a plane) became the active place list in between."""
        self.delayDisplay("Landmark placement stays on its side")
        widget = self._widget()
        selection = slicer.app.applicationLogic().GetSelectionNode()
        for side_index, panel, other in ((0, widget.left_panel, widget.right_panel),
                                         (1, widget.right_panel, widget.left_panel)):
            widget.side_selector.setCurrentIndex(side_index)
            slicer.app.processEvents()
            own_id, other_id = panel.markup_node_id, other.markup_node_id
            landmark = panel.measurement_stack.currentWidget().landmark_stack.currentWidget().landmark
            self.assertFalse(landmark.placed)
            landmark.stop_interaction()
            # the other side's list and then a plane become active before placing
            selection.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsPlaneNode")
            selection.SetActivePlaceNodeID(other_id)
            landmark.start_interaction()
            self.assertEqual(selection.GetActivePlaceNodeID(), own_id)
            self.assertEqual(selection.GetActivePlaceNodeClassName(), "vtkMRMLMarkupsFiducialNode")
            stray = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "stray list")
            selection.SetActivePlaceNodeID(stray.GetID())
            selection.SetActivePlaceNodeID(other_id)
            self.assertEqual(selection.GetActivePlaceNodeID(), own_id)
            # place the point the way Slicer does: into the active list
            active = slicer.mrmlScene.GetNodeByID(selection.GetActivePlaceNodeID())
            active.AddControlPoint(10.0 * side_index, 5.0, 3.0)
            slicer.app.processEvents()
            self.assertTrue(landmark.placed)
            other_node = slicer.mrmlScene.GetNodeByID(other_id)
            self.assertNotIn(landmark.name, [other_node.GetNthControlPointLabel(i)
                                             for i in range(other_node.GetNumberOfControlPoints())])
            slicer.mrmlScene.RemoveNode(stray)
        # once nothing waits, other modules may change the active list again
        widget.left_panel.deactivate()
        widget.right_panel.deactivate()
        free = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "free list")
        selection.SetActivePlaceNodeID(free.GetID())
        self.assertEqual(selection.GetActivePlaceNodeID(), free.GetID())

    def test_widget(self):
        self.delayDisplay("Module widget")
        widget = self._widget()
        self.assertEqual(slicer.modules.doggybone.title, "DoggyBone3D")
        for name in ("opacity_slider", "guide_extrude_button", "guide_export_button", "left_panel", "right_panel"):
            self.assertIsNotNone(getattr(widget, name, None), name)
        self.assertTrue(widget.guide_export_button.text.startswith("Export guides"))
        # the panel sits in Slicer's main window - no separate window (macOS: another Space)
        self.assertIs(widget.parent.window(), slicer.util.mainWindow())
        main = slicer.util.mainWindow()
        strays = [w for w in qt.QApplication.topLevelWidgets()
                  if w is not main and w.visible and widget.parent.isAncestorOf(w) is False
                  and w.isAncestorOf(widget.parent)]
        self.assertEqual(strays, [])

    def test_measurement_labels(self):
        self.delayDisplay("Measurement labels")
        import math
        from DoggyboneLib import measurement_logic as ml
        femur = ml.VarusValgusFemurMeasurement()
        femur.side = "right"

        def aldfa(target):
            dz = 24.0 * math.tan(math.radians(target - 90.0))
            points = {"medial femur condyle": np.array([-12.0, 0, 10]), "lateral femur condyle": np.array([12.0, 0, 10 - dz]),
                      "Femur midpoint 33%": np.array([0.0, 0, 140]), "Femur midpoint 50%": np.array([0.0, 0, 80])}
            radii = {name: 9.0 for name in points}
            return femur._measure(points, radii)

        value, label = aldfa(94.0)
        self.assertAlmostEqual(value, 94.0, places=1)
        self.assertEqual(label, "aLDFA - normal")
        self.assertEqual(aldfa(96.0)[1], "aLDFA - Varus")
        self.assertEqual(aldfa(91.0)[1], "aLDFA - Valgus")
        # the tibial varus/valgus measurement has no eminence -> proximal-midpoint axis any more
        self.assertNotIn("Proximal tibial axis", ml.VarusValgusTibiaMeasurement.AXIS_LABELS)

    def test_geometry_regression(self):
        self.delayDisplay("Geometry regression tests")
        path = os.path.join(MODULE_PATH, "Testing", "Python", "test_doggybone_geometry.py")
        if not os.path.exists(path):
            self.delayDisplay("Geometry tests not installed with this build - skipped")
            return
        import importlib.util, unittest
        spec = importlib.util.spec_from_file_location("doggybone_geometry_tests", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(module))
        self.assertTrue(result.wasSuccessful(), f"{len(result.failures)} failures, {len(result.errors)} errors")

    def test_split_axis_prediction(self):
        """A cut between the two shaft-axis landmarks: close to the distal landmark the axis stays on the
        proximal fragment (same prediction as a cut distal to both, targets are hit); close to the
        proximal landmark the axis goes with the moved distal fragment (the joint angle of that
        fragment then does not change by rotating it)."""
        self.delayDisplay("Correction prediction with a split shaft axis")
        widget = self._widget()
        panel = self._place_femur_landmarks(widget)
        try:
            widget.osteotomy_bone.setCurrentText("Femur")
            normal = np.array([0.0, 0.0, -1.0])                     # proximal -> distal
            angle = np.radians(6.0)
            rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
            predicted = {}
            for level in (90.0, 40.0, 135.0):    # near the 50 % landmark / distal to both / near the 33 % one
                origin = np.array([0.0, 0.0, level])
                H = np.eye(4)
                H[:3, :3] = rotation
                H[:3, 3] = origin - rotation @ origin
                result = widget._predict_measurements("right", "Femur", H, origin, normal, True)
                self.assertEqual(result["axis_split"], level != 40.0)
                predicted[level] = result["wedge"]
            self.assertAlmostEqual(predicted[90.0], predicted[40.0], places=2)
            original = widget._get_measurement_by_name(panel, widget.WEDGE_MEASUREMENT_NAME["Femur"])()[1]
            self.assertAlmostEqual(predicted[135.0], original, places=2)
            for level in (90.0, 40.0):
                R, info = widget._desired_correction_rotation("right", "Femur", True, np.array([0.0, 0.0, level]), normal)
                self.assertIsNotNone(R, info)
                self.assertAlmostEqual(info["predicted"]["wedge"], widget.target_wedge_value.value, places=1)
                self.assertAlmostEqual(info["predicted"]["torsion"], widget.target_rotation_value.value, places=1)
        finally:
            self._remove_landmarks(panel)

    def test_guide_export(self):
        """All guide bodies are found with their own side / bone / mode, written as closed, centred STLs,
        and a later plan change marks the guide as outdated."""
        self.delayDisplay("Guide export")
        import tempfile, shutil
        widget = self._widget()
        widget.osteotomy_side.setCurrentText("Left")
        widget.osteotomy_bone.setCurrentText("Femur")
        widget._guide_mode = "saw"
        plane = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsPlaneNode", widget._plane_node_name("left", "Femur"))
        plane.SetOrigin(0, 0, 50)
        plane.SetNormal(0, 0, 1)
        sphere = vtk.vtkSphereSource()
        sphere.SetCenter(30, 40, 50)
        sphere.SetRadius(10)
        sphere.Update()
        widget._set_guide_body(sphere.GetOutput())
        guides = widget._all_guide_bodies()
        self.assertEqual(len(guides), 1)
        body, side, bone, mode = guides[0]
        self.assertEqual((side, bone, mode), ("Left", "Femur", "saw"))
        self.assertEqual(widget._guide_changed_parts(body, side, bone, mode), [])
        self.assertEqual(widget._mesh_check(body.GetPolyData()), (1, 0))
        folder = tempfile.mkdtemp()
        try:
            path = os.path.join(folder, "guide.stl")
            ok, _bounds = widget._write_centred_stl(body.GetPolyData(), path)
            self.assertTrue(ok)
            reader = vtk.vtkSTLReader()
            reader.SetFileName(path)
            reader.Update()
            bounds = reader.GetOutput().GetBounds()
            for low, high in zip(bounds[0::2], bounds[1::2]):
                self.assertAlmostEqual(low + high, 0.0, places=3)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        plane.SetOrigin(0, 0, 53)
        self.assertEqual(widget._guide_changed_parts(body, side, bone, mode), ["cutting planes"])
