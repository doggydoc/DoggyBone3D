# DoggyBone3D - canine osteotomy planning and patient-specific cutting guides for 3D Slicer
# Copyright (c) 2026 Matthias Frank, Kleintierklinik Frank & Partner, Freiburg, Germany
# Licensed under the MIT License, see LICENSE in the repository root.

"""SulcusPinMixin: guide pin for the MaMaMia trochlear (sulcus) prosthesis (Intrauma), built as one
more sleeve into the femoral saw guide, with the cut plane of the trochlea shown on demand.

The pin is always perpendicular to the condylar axis (medial -> lateral femur condyle) - in the frontal
plane it stays coupled to that axis. A plane gizmo carries it: the two arrows shift it in the frontal
plane (along the condylar axis and proximal / distal), the ring tilts it in the sagittal plane (rotation
about the condylar axis). Default: entry in the middle between the condyles on the cranial bone surface,
drilled cranial -> caudal."""

from DoggyboneUI.common import *


class SulcusPinMixin:
    SULCUS_DIAMETERS = ("1.0 mm", "1.2 mm", "1.6 mm", "1.8 mm", "2.0 mm")    # the fixation pin sizes
    SULCUS_BONE = "Femur"

    def _sulcus_names(self, side):
        side = side.lower()
        return f"Doggybone {side} sulcus pin gizmo", f"Doggybone {side} sulcus pin"

    def _sulcus_diameter(self):
        """Pin diameter while the trochlea pin / cut plane is in use (saw guide: 'MaMaMia prosthesis' on;
        trochlea guide: always - its gizmo carries the pin axis AND the PGR cut plane), else None."""
        button = getattr(self, "sulcus_pin_button", None)
        box = getattr(self, "guide_sulcus_pin", None)
        if box is None:
            return None
        trochlea = getattr(self, "_guide_mode", "saw") == "trochlea"
        if trochlea and self._trochlea_variant() == "none":
            return None                                     # trochlea 'None': inactive
        if not trochlea and (button is None or not button.checked):
            return None
        return float(box.currentText.split()[0])

    def _sulcus_plane_name(self, side):
        return f"Doggybone {side.lower()} sulcus cut plane"

    def _sulcus_disc_radius(self, side):
        """Radius of the trochlear disc that is cut off: half the condylar width + 3 mm (whole sulcus)."""
        medial, lateral = (self._named_position(side.lower(), n) for n in self.ML_LANDMARKS[self.SULCUS_BONE])
        if medial is None or lateral is None:
            return 12.0
        return 0.5 * float(np.linalg.norm(np.asarray(lateral) - np.asarray(medial))) + 3.0

    def _sulcus_removal(self):
        """For the export of the osteotomised femur: the external disc of the sulcus as a closed body
        (cylinder around the pin axis, radius of the shown cut plane, from the cut plane 'Cut depth' below
        the pin's entry out to well above the bone) and the pin entry - or None (option off / no pin)."""
        button = getattr(self, "sulcus_pin_button", None)
        if button is None or not button.checked or self._sulcus_diameter() is None:
            return None             # only the femoral saw guide's MaMaMia option shapes the corrected bone
        pin = self._sulcus_pin_plan(float(self.guide_gap.value))
        if pin is None:
            return None
        a = guide_logic.unit(np.asarray(pin["axis"], float))
        entry = np.asarray(pin["entry"], float)
        base = entry - float(self.sulcus_depth.value) * a
        height = 40.0
        cylinder = vtk.vtkCylinderSource()                  # along y, centred at the origin
        cylinder.SetRadius(self._sulcus_disc_radius(self._sulcus_side()))
        cylinder.SetHeight(height)
        cylinder.SetResolution(64)
        cylinder.CappingOn()
        y = np.array([0.0, 1.0, 0.0])
        axis = np.cross(y, a)
        angle = float(np.degrees(np.arccos(np.clip(float(np.dot(y, a)), -1.0, 1.0))))
        transform = vtk.vtkTransform()
        transform.PostMultiply()
        if np.linalg.norm(axis) > 1e-9:
            transform.RotateWXYZ(angle, *[float(v) for v in axis])
        elif float(np.dot(y, a)) < 0:
            transform.RotateX(180.0)
        transform.Translate(*[float(v) for v in base + 0.5 * height * a])
        placed = vtk.vtkTransformPolyDataFilter()
        placed.SetInputConnection(cylinder.GetOutputPort())
        placed.SetTransform(transform)
        triangles = vtk.vtkTriangleFilter()
        triangles.SetInputConnection(placed.GetOutputPort())
        triangles.Update()
        body = vtk.vtkPolyData()
        body.DeepCopy(triangles.GetOutput())
        return body, entry

    def _update_sulcus_cut_plane(self, pin=None):
        """Cut plane of the trochlea: perpendicular to the pin, 'Cut depth' below the pin's entry into the
        bone (the cannulated cutter runs over the pin) - a thin disc over the width of the condyles."""
        side = self._sulcus_side()
        name = self._sulcus_plane_name(side)
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if pin is None and self._sulcus_diameter() is not None:
            pin = self._sulcus_pin_plan(float(self.guide_gap.value))
        # the cut plane is always shown while the pin is in use (PGR and MaMaMia) - the cut is planned with it
        if pin is None:
            if node is not None:
                slicer.mrmlScene.RemoveNode(node)
            return None
        a = np.asarray(pin["axis"], float)
        depth = float(self.sulcus_depth.value)
        centre = np.asarray(pin["entry"], float) - depth * a
        radius = self._sulcus_disc_radius(side)
        disc = vtk.vtkRegularPolygonSource()
        disc.SetNumberOfSides(48)
        disc.SetRadius(radius)
        disc.SetCenter(*[float(v) for v in centre - 0.3 * a])
        disc.SetNormal(*[float(v) for v in a])
        slab = vtk.vtkLinearExtrusionFilter()
        slab.SetInputConnection(disc.GetOutputPort())
        slab.SetExtrusionTypeToNormalExtrusion()
        slab.SetVector(*[float(v) for v in a])
        slab.SetScaleFactor(0.6)                      # 0.6 mm thick: visible also edge-on
        slab.CappingOn()
        slab.Update()
        if node is None:
            node = slicer.modules.models.logic().AddModel(slab.GetOutput())
            node.SetName(name)
            display = node.GetDisplayNode()
            display.SetColor(0.95, 0.55, 0.1)
            display.SetOpacity(0.45)
            display.SetBackfaceCulling(False)
        else:
            node.SetAndObservePolyData(slab.GetOutput())
        node.GetDisplayNode().SetVisibility(True)
        return depth

    def _sulcus_side(self):
        return self.osteotomy_side.currentText

    def _sulcus_frame(self, side):
        """(condylar axis c, shaft y _|_ c, cranial z _|_ c, condyle midpoint) or an error text."""
        bone = self.SULCUS_BONE
        shaft, _ml, _ap, error = self._get_anatomical_frame(side.lower(), bone)
        if error:
            return None, error
        medial_name, lateral_name = self.ML_LANDMARKS[bone]
        medial = self._named_position(side.lower(), medial_name)
        lateral = self._named_position(side.lower(), lateral_name)
        if medial is None or lateral is None:
            return None, f"Place '{medial_name}' and '{lateral_name}' first."
        c = guide_logic.unit(np.asarray(lateral, float) - np.asarray(medial, float))
        y = np.asarray(shaft, float) - float(np.dot(shaft, c)) * c
        y = guide_logic.unit(y)
        cranial = np.cross(shaft, c) if side.lower() == "left" else np.cross(c, shaft)
        cranial = cranial - float(np.dot(cranial, c)) * c
        z = guide_logic.unit(cranial)
        y = guide_logic.unit(np.cross(z, c))                       # right-handed (c, y, z)
        return (c, y, z, 0.5 * (np.asarray(medial, float) + np.asarray(lateral, float))), None

    def _sulcus_bone(self, side):
        """Femur surface alone (no patella in front of the trochlea), else the whole segmentation."""
        polydata = None
        if hasattr(self, "_single_bone_polydata"):
            try:
                polydata, _note = self._single_bone_polydata(self.SULCUS_BONE, side)
            except Exception:
                polydata = None
        return polydata if polydata is not None else self._get_bone_polydata()

    def _on_sulcus_pin_changed(self, *_args):
        side = self._sulcus_side()
        gizmo_name, pin_name = self._sulcus_names(side)
        diameter = self._sulcus_diameter()
        if diameter is None:
            # option off: hidden, not deleted - the trochlea guide uses the same gizmo
            for name in (gizmo_name, pin_name, self._sulcus_plane_name(side)):
                node = slicer.mrmlScene.GetFirstNodeByName(name)
                if node is not None and node.GetDisplayNode() is not None:
                    node.GetDisplayNode().SetVisibility(False)
            self.guide_status.setText("MaMaMia pin off (not built into the saw guide).")
            return
        frame, error = self._sulcus_frame(side)
        if error:
            self.guide_status.setText(f"MaMaMia pin: {error}")
            return
        gizmo = slicer.mrmlScene.GetFirstNodeByName(gizmo_name)
        if gizmo is None:
            c, y, z, mid = frame
            bone = self._sulcus_bone(side)
            obb = self._pin_obb_tree(bone)
            # start in the trochlea: from the level of the condyles move proximally until the pin runs
            # through solid bone (at the condyle level the ray falls into the intercondylar fossa)
            shaft = self._get_anatomical_frame(side.lower(), self.SULCUS_BONE)[0]
            proximal = guide_logic.unit(-(np.asarray(shaft, float) - float(np.dot(shaft, c)) * c))
            candidates = []
            for s in np.arange(0.0, 30.5, 1.0):
                p = mid + s * proximal
                hits = guide_logic.line_hits(obb, p + 60.0 * z, p - 60.0 * z)
                if len(hits):
                    candidates.append((float(np.dot(hits[0] - hits[-1], z)), np.asarray(hits[0], float)))
            if candidates:
                best = max(length for length, _e in candidates)
                entry = next(e for length, e in candidates if length >= 0.9 * best)
            else:
                entry = mid
            gizmo = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsPlaneNode", gizmo_name)
            gizmo.CreateDefaultDisplayNodes()
            display = gizmo.GetDisplayNode()
            display.SetColor(0.85, 0.2, 0.85)
            display.SetSelectedColor(0.85, 0.2, 0.85)
            display.SetFillOpacity(0.1)
            display.SetPropertiesLabelVisibility(False)
            display.SetPointLabelsVisibility(False)
            display.SetHandlesInteractive(True)
            display.SetTranslationHandleVisibility(True)
            display.SetRotationHandleVisibility(True)
            display.SetScaleHandleVisibility(False)
            display.SetTranslationHandleComponentVisibility([True, True, False, False])   # frontal shift
            display.SetRotationHandleComponentVisibility([True, False, False, False])     # about the condylar axis
            display.SetInteractionHandleScale(3.0)
            self._sulcus_updating = True
            try:
                gizmo.SetAxesWorld([float(v) for v in c], [float(v) for v in y], [float(v) for v in z])
                gizmo.SetOriginWorld(*[float(v) for v in entry + 4.0 * z])
                gizmo.SetSize(8.0, 8.0)
            finally:
                self._sulcus_updating = False
            gizmo.AddObserver(slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
                              lambda caller, event: self._on_sulcus_gizmo_moved(final=False))
            gizmo.AddObserver(slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent,
                              lambda caller, event: self._on_sulcus_gizmo_moved(final=True))
        self._on_sulcus_gizmo_moved(final=True)
        self._sync_sulcus_visibility()

    def _sulcus_axes(self, gizmo):
        x, y, z = [0.0] * 3, [0.0] * 3, [0.0] * 3
        gizmo.GetAxesWorld(x, y, z)
        origin = [0.0] * 3
        gizmo.GetOriginWorld(origin)
        return np.asarray(origin, float), np.asarray(z, float)

    def _on_sulcus_gizmo_moved(self, final=False):
        """Keep the pin perpendicular to the condylar axis (only the sagittal tilt is free), rebuild the
        pin model and report its angles."""
        if getattr(self, "_sulcus_updating", False):
            return
        side = self._sulcus_side()
        gizmo_name, pin_name = self._sulcus_names(side)
        gizmo = slicer.mrmlScene.GetFirstNodeByName(gizmo_name)
        diameter = self._sulcus_diameter()
        if gizmo is None or diameter is None:
            return
        frame, error = self._sulcus_frame(side)
        if error:
            self.guide_status.setText(f"MaMaMia pin: {error}")
            return
        c, y0, z0, _mid = frame
        origin, z = self._sulcus_axes(gizmo)
        z = z - float(np.dot(z, c)) * c                        # coupled to the condylar axis
        if np.linalg.norm(z) < 1e-6:
            z = z0
        z = guide_logic.unit(z)
        if float(np.dot(z, z0)) < 0.0:
            z = -z                                              # always drilled from cranial
        y = guide_logic.unit(np.cross(z, c))
        self._sulcus_updating = True
        try:
            gizmo.SetAxesWorld([float(v) for v in c], [float(v) for v in y], [float(v) for v in z])
        finally:
            self._sulcus_updating = False
        if not final:
            return
        pin = self._sulcus_pin_plan(float(self.guide_gap.value))
        node = slicer.mrmlScene.GetFirstNodeByName(pin_name)
        if pin is None:
            self.guide_status.setText("MaMaMia pin: the pin axis misses the femur - move the gizmo onto the trochlea.")
            return
        a = np.asarray(pin["axis"], float)
        line = vtk.vtkLineSource()
        line.SetPoint1(*[float(v) for v in np.asarray(pin["far"], float) - 3.0 * a])
        line.SetPoint2(*[float(v) for v in np.asarray(pin["top"], float) + 8.0 * a])
        tube = vtk.vtkTubeFilter()
        tube.SetInputConnection(line.GetOutputPort())
        tube.SetRadius(0.5 * diameter)
        tube.SetNumberOfSides(20)
        tube.CappingOn()
        tube.Update()
        if node is None:
            node = slicer.modules.models.logic().AddModel(tube.GetOutput())
            node.SetName(pin_name)
            node.GetDisplayNode().SetColor(0.85, 0.2, 0.85)
        else:
            node.SetAndObservePolyData(tube.GetOutput())
        node.GetDisplayNode().SetVisibility(True)
        shaft = self._get_anatomical_frame(side.lower(), self.SULCUS_BONE)[0]
        to_shaft = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a, shaft))), 0.0, 1.0))))
        # sagittal tilt against 'perpendicular to the shaft': + = the cranial (entry) end lies further distal
        tilt = float(np.degrees(np.arcsin(np.clip(float(np.dot(a, shaft)), -1.0, 1.0))))
        lean = ("perpendicular to the shaft" if abs(tilt) < 0.05 else
                f"entry end tilted {abs(tilt):.1f}° {'distally' if tilt > 0 else 'proximally'}")
        depth = self._update_sulcus_cut_plane(pin)
        if getattr(self, "_guide_mode", "saw") == "trochlea" and hasattr(self, "_store_trochlea_plan"):
            self._store_trochlea_plan()
        self._sulcus_report = dict(diameter=diameter, to_shaft=to_shaft, tilt=tilt, bone_length=pin["bone_length"],
                                   cut_depth=depth)
        self.guide_status.setText(
            f"MaMaMia pin Ø {diameter:.1f} mm: perpendicular to the condylar axis; "
            f"sagittal: {lean} (angle to the femoral shaft axis {to_shaft:.1f}°), "
            f"bone along the pin {pin['bone_length']:.1f} mm"
            + (f", cut plane {depth:.1f} mm below the entry. " if depth is not None else ". ")
            + "Arrows: shift in the frontal plane, ring: tilt in the sagittal plane. "
            + ("PGR: the cut plane is set with its own gizmo (blue plane) - the guide ends flush in it."
               if self._trochlea_variant() == "pgr"
               else "Planning only - built into the saw guide of the osteotomy."
               if self._guide_mode_is_trochlea() and not self._trochlea_beta_enabled()
               and self._trochlea_with_osteotomy()
               else "Built into the guide with 'Extrude guide'."))

    def _sulcus_pin_plan(self, gap):
        """The sulcus pin as a guide pin dict (sleeve + bore in the saw guide), or None."""
        diameter = self._sulcus_diameter()
        if diameter is None or self.osteotomy_bone.currentText != self.SULCUS_BONE:
            return None
        side = self._sulcus_side()
        gizmo = slicer.mrmlScene.GetFirstNodeByName(self._sulcus_names(side)[0])
        if gizmo is None:
            return None
        origin, z = self._sulcus_axes(gizmo)
        obb = self._pin_obb_tree(self._sulcus_bone(side))
        pin = guide_logic.plan_pin(obb, origin, guide_logic.unit(z), diameter, gap)
        if "error" in pin:
            return None
        pin["label"], pin["segment"] = "S", "sulcus"
        return pin

    def _apply_trochlea_planning_only(self, trochlea):
        """Trochlea (beta off): pin planning only - the guide building controls are hidden while it is
        shown and come back for the other guides."""
        tools = getattr(self, "_guide_tool_buttons", {})
        gap_field = getattr(self, "guide_gap", None)
        widgets = [tools.get("brush_add"), tools.get("brush_remove"), tools.get("trim"),
                   getattr(self, "guide_brush_radius", None), getattr(self, "_brush_size_label", None),
                   getattr(self, "guide_delete_button", None), getattr(self, "guide_extrude_button", None),
                   getattr(self, "guide_label_mode", None), getattr(self, "guide_undo_trim_button", None),
                   getattr(self, "guide_export_button", None), getattr(self, "export_corrected_bone_button", None),
                   getattr(self, "export_report_button", None),
                   gap_field.parentWidget() if gap_field is not None else None]          # the guide parameters
        hidden = self.__dict__.setdefault("_trochlea_planning_hidden", [])
        button = getattr(self, "sulcus_pin_button", None)
        if trochlea and button is not None:
            planned = self._trochlea_variant() == "mamamia"
            if button.checked != planned:
                button.setChecked(planned)              # planned here -> built into the saw guide
        # with an osteotomy of the femur the pin goes into its saw guide (planning only here); without one
        # the trochlea guide itself is built - only with the MaMaMia pin
        if trochlea and self._trochlea_with_osteotomy():
            auto = self.__dict__.get("_guide_auto_hidden", [])
            for widget in widgets:
                if widget is None:
                    continue
                was_auto = any(widget is other for other in auto)
                if was_auto:                              # hidden only for the moment by the panel fitter
                    auto[:] = [other for other in auto if other is not widget]
                if (not widget.isHidden() or was_auto) and not any(widget is h for h in hidden):
                    widget.setVisible(False)
                    hidden.append(widget)
        else:
            for widget in hidden:
                try:
                    widget.setVisible(True)
                except ValueError:
                    pass
            hidden[:] = []

    def _trochlea_with_osteotomy(self):
        """True if a cutting plane of the femur (this side) exists - then the MaMaMia pin is part of the
        osteotomy's saw guide and '3. Trochlea' only plans it."""
        side = self._sulcus_side().lower()
        bone = getattr(self, "SULCUS_BONE", "Femur")
        try:
            names = (self._plane_node_name(side, bone), self._distal_plane_node_name(side, bone))
        except Exception:
            return False
        return any(slicer.mrmlScene.GetFirstNodeByName(name) is not None for name in names)

    @staticmethod
    def _trochlea_beta_enabled():
        """Trochlea part (3rd guide 'Trochlea', MaMaMia pin / PGR cut in the saw guide): beta - off unless
        the setting 'Doggybone/TrochleaBeta' is true."""
        value = qt.QSettings().value("Doggybone/TrochleaBeta", "false")
        return str(value).lower() in ("true", "1", "yes")

    def _sync_sulcus_visibility(self):
        """The MaMaMia pin belongs to the saw guide (uncut bone): its controls, gizmo, pin and cut plane are
        shown only with the guide section open in saw mode on the femur - never in the reduction guide."""
        mode = getattr(self, "_guide_mode", "saw")
        trochlea = mode == "trochlea"
        saw = mode == "saw" or trochlea
        panel = getattr(self, "_guide_collapsible", None)
        femur = self.osteotomy_bone.currentText == self.SULCUS_BONE
        widget = getattr(self, "_sulcus_widget", None)
        if widget is not None:
            widget.setVisible(saw and femur)
        trochlea_button = getattr(self, "guide_mode_trochlea", None)
        if trochlea_button is not None:
            trochlea_button.setEnabled(femur)                  # the trochlea guide: femur only
        # saw guide: the 'MaMaMia prosthesis' switch; trochlea guide: its variant and fixation pins instead
        if hasattr(self, "_sync_trochlea_items"):
            self._sync_trochlea_items(trochlea)
        if hasattr(self, "_relayout_guide_panel"):
            qt.QTimer.singleShot(0, self._relayout_guide_panel)
        # trochlea guide: no 'Saw guide' choice - 'Trochlea' takes its place at the left of the row
        grid = getattr(self, "_guide_tools_grid", None)
        label = getattr(self, "_trochlea_variant_label", None)
        if grid is not None and label is not None and getattr(self, "_trochlea_at_left", None) != trochlea:
            self._trochlea_at_left = trochlea
            depth_label = getattr(self, "_sulcus_depth_label", None)
            depth = getattr(self, "sulcus_depth", None)
            pin_label = getattr(self, "_sulcus_pin_label", None)
            pin_box = getattr(self, "guide_sulcus_pin", None)
            movable = [label, self.trochlea_variant] + [w for w in (depth_label, depth, pin_label, pin_box)
                                                         if w is not None]
            for widget in movable:
                if widget.parentWidget() is not None and widget.parentWidget().layout() is not None:
                    widget.parentWidget().layout().removeWidget(widget)
                grid.removeWidget(widget)
            # 'Cut depth' right behind 'Trochlea': same row in the trochlea guide, below it in the saw guide
            if trochlea:
                grid.addWidget(label, 2, 0)
                grid.addWidget(self.trochlea_variant, 2, 1)
                depth_row = 2
            else:
                grid.addWidget(label, 2, 2, qt.Qt.AlignRight | qt.Qt.AlignVCenter)
                grid.addWidget(self.trochlea_variant, 2, 3)
                depth_row = 3
            if depth_label is not None and depth is not None:
                grid.addWidget(depth_label, depth_row, 2, qt.Qt.AlignRight | qt.Qt.AlignVCenter)
                grid.addWidget(depth, depth_row, 3)
                depth_label.setMinimumWidth(0)
                depth_label.setMaximumWidth(16777215)
            if pin_label is not None and pin_box is not None:
                # 'Pin Ø' of the MaMaMia pin: left in the row under 'Trochlea' (both guides)
                grid.addWidget(pin_label, 3, 0)
                grid.addWidget(pin_box, 3, 1)
        # 'Trochlea' choice for both: saw guide None / MaMaMia pin, trochlea guide MaMaMia pin / PGR cut
        # 'Cut depth' (below the pin entry): MaMaMia only - the PGR plane is set directly with its gizmo
        cut_depth = saw and femur and self._trochlea_variant() == "mamamia"
        pin_size = saw and femur and self._trochlea_variant() == "mamamia"       # PGR: no pin sleeve
        for name, visible in (("sulcus_pin_button", False), ("trochlea_variant", saw and femur),
                              ("_trochlea_variant_label", saw and femur),
                              ("sulcus_depth", cut_depth), ("_sulcus_depth_label", cut_depth),
                              ("guide_sulcus_pin", pin_size), ("_sulcus_pin_label", pin_size)):
            item = getattr(self, name, None)
            if item is not None:
                item.setVisible(visible)
        if not self._trochlea_beta_enabled():
            # beta off: '3. Trochlea' only PLANS the MaMaMia pin (position / orientation) - no guide is built,
            # no PGR; the saw guide has no trochlea option. 'Doggybone/TrochleaBeta' = true: everything.
            hidden = ["_sulcus_widget"] + ([] if trochlea else
                                           ["trochlea_variant", "_trochlea_variant_label", "sulcus_depth",
                                            "_sulcus_depth_label", "guide_sulcus_pin", "_sulcus_pin_label"])
            for name in hidden:
                item = getattr(self, name, None)
                if item is not None:
                    item.setVisible(False)
            self._apply_trochlea_planning_only(trochlea)
            # the MaMaMia pin planned under '3. Trochlea' is part of the saw guide (sleeve) - no PGR there
            button = getattr(self, "sulcus_pin_button", None)
            box = getattr(self, "trochlea_variant", None)
            if box is not None and box.findText("None") >= 0 and box.findText("PGR cut") >= 0:
                want = "MaMaMia pin" if button is not None and button.checked else "None"
                if box.currentText != want:
                    was = box.blockSignals(True)
                    box.setCurrentText(want)
                    box.blockSignals(was)
        show = (saw and femur and panel is not None and not panel.collapsed
                and self._sulcus_diameter() is not None)
        pgr = show and hasattr(self, "_trochlea_variant") and self._trochlea_variant() == "pgr"
        side = self._sulcus_side()
        for name in self._sulcus_names(side) + (self._sulcus_plane_name(side),):
            node = slicer.mrmlScene.GetFirstNodeByName(name)
            if node is not None and node.GetDisplayNode() is not None:
                node.GetDisplayNode().SetVisibility(show and not pgr)     # PGR: its own plane instead
        if hasattr(self, "_pgr_plane_node"):
            plane = self._pgr_plane_node(create=pgr)
            if plane is not None and plane.GetDisplayNode() is not None:
                plane.GetDisplayNode().SetVisibility(pgr)
