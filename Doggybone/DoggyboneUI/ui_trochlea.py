# DoggyBone3D - canine osteotomy planning and patient-specific cutting guides for 3D Slicer
# Copyright (c) 2026 Matthias Frank, Kleintierklinik Frank & Partner, Freiburg, Germany
# Licensed under the MIT License, see LICENSE in the repository root.

"""TrochleaGuideMixin: the third guide - a guide on the femur as it is, WITHOUT an osteotomy, for a
trochlear prosthesis: either the saw slot for the PGR resection or the guide pin of the MaMaMia
prosthesis (Intrauma). The same two variants can be added to the femoral saw guide ('Trochlea' box:
None / MaMaMia pin / PGR cut).

Both variants use the MaMaMia pin gizmo of SulcusPinMixin (pin perpendicular to the condylar axis,
shifted in the frontal plane, tilted in the sagittal plane). PGR: the saw slot lies in the cut plane
of the trochlea - perpendicular to that axis, 'Cut depth' below the pin's entry (the same plane as the
MaMaMia cutter). MaMaMia: one sleeve over the pin axis. No fixation pins are set by the user (pins
already in the scene are still built). Needs only the femur landmarks of the anatomical frame
(midpoints 33 % / 50 %, medial / lateral condyle) - no correction planning."""

from DoggyboneUI.common import *


class TrochleaGuideMixin:
    TROCHLEA_VARIANT_ITEMS = ("MaMaMia pin", "PGR cut")          # trochlea guide
    SAW_TROCHLEA_ITEMS = ("None", "MaMaMia pin", "PGR cut")        # saw (cutting) guide: + pin sleeve / PGR slot

    def _sync_trochlea_items(self, trochlea):
        """The 'Trochlea' choice: trochlea guide -> MaMaMia pin / PGR cut; saw guide -> None / MaMaMia pin
        (the MaMaMia pin sleeve in the femoral saw guide)."""
        box = getattr(self, "trochlea_variant", None)
        if box is None:
            return
        items = list(self.TROCHLEA_VARIANT_ITEMS if trochlea else self.SAW_TROCHLEA_ITEMS)
        if [box.itemText(i) for i in range(box.count)] == items:
            return
        if trochlea:
            want = getattr(self, "_trochlea_choice", "MaMaMia pin")
        else:
            button = getattr(self, "sulcus_pin_button", None)
            want = getattr(self, "_saw_trochlea_choice", "MaMaMia pin") \
                if button is not None and button.checked else "None"
        box.blockSignals(True)
        box.clear()
        box.addItems(items)
        box.setCurrentText(want)
        box.blockSignals(False)

    def _trochlea_variant(self):
        """Variant for the CURRENT guide mode. The one 'Trochlea' box shows the saw guide's choice (None /
        MaMaMia / PGR) or the trochlea guide's (MaMaMia / PGR); a call made for the other mode (e.g. the
        trochlea pin tracts while the saw guide is shown) reads that mode's remembered choice instead."""
        box = getattr(self, "trochlea_variant", None)
        text = box.currentText if box is not None else "None"
        if box is not None:
            saw_items_shown = box.findText("None") >= 0
            if getattr(self, "_guide_mode", "saw") == "trochlea" and saw_items_shown:
                text = getattr(self, "_trochlea_choice", "MaMaMia pin")
            elif getattr(self, "_guide_mode", "saw") != "trochlea" and not saw_items_shown:
                button = getattr(self, "sulcus_pin_button", None)
                text = (getattr(self, "_saw_trochlea_choice", "MaMaMia pin")
                        if button is not None and button.checked else "None")
        return "pgr" if text.startswith("PGR") else "mamamia" if text.startswith("MaMaMia") else "none"

    def _trochlea_variant_text(self, variant=None):
        variant = variant or self._trochlea_variant()
        return "PGR cut" if variant == "pgr" else "MaMaMia pin" if variant == "mamamia" else "none"

    def _guide_file_suffix(self, node, mode):
        """Last part of the STL file name: red (reduction), cut (saw), pgr / mmm (trochlea guide)."""
        if mode == "reduction":
            return "red"
        if mode == "trochlea":
            return "pgr" if (node.GetAttribute("Doggybone.TrochleaVariant") if node is not None else "") == "pgr" \
                else "mmm"
        return "cut"

    @staticmethod
    def _guide_kind_text(mode):
        return {"reduction": "reduction guide", "trochlea": "trochlea guide"}.get(mode, "osteotomy guide")

    def _sync_trochlea_mode_for_bone(self, bone=None):
        """The trochlea guide exists for the femur only: its mode button is off for the tibia, and a
        switch to the tibia while it is shown goes back to the saw guide."""
        button = getattr(self, "guide_mode_trochlea", None)
        if button is None:
            return
        femur = (bone or self.osteotomy_bone.currentText) == self.SULCUS_BONE
        button.setEnabled(femur)
        if not femur and button.checked:
            self.guide_mode_saw.setChecked(True)

    # --- start / footprint ---------------------------------------------------------------------
    def _trochlea_gizmo(self, create=True):
        side = self._sulcus_side()
        gizmo = slicer.mrmlScene.GetFirstNodeByName(self._sulcus_names(side)[0])
        if gizmo is None and create and self._guide_mode_is_trochlea() and self._trochlea_variant() != "none":
            self._on_sulcus_pin_changed()                     # places the pin gizmo on the trochlea
            gizmo = slicer.mrmlScene.GetFirstNodeByName(self._sulcus_names(side)[0])
        return gizmo

    def _trochlea_centre(self):
        """(centre of the guide region, error): the pin gizmo on the trochlea (placed now if missing)."""
        if self.osteotomy_bone.currentText != self.SULCUS_BONE:
            return None, "the trochlea guide is for the femur only - choose the femur."
        frame, error = self._sulcus_frame(self._sulcus_side())
        if error:
            return None, error
        gizmo = self._trochlea_gizmo()
        if gizmo is None:
            return frame[3], None
        origin, _z = self._sulcus_axes(gizmo)
        return origin, None

    def _trochlea_start_text(self):
        if self.osteotomy_bone.currentText != self.SULCUS_BONE:
            return "Trochlea guide: femur only - choose the femur in Osteotomy Planning."
        frame, error = self._sulcus_frame(self._sulcus_side())
        if error:
            return ("Trochlea guide: " + error + " (femur landmarks: the midpoints 33 % / 50 % and the medial / "
                    "lateral condyle - no osteotomy or correction needed).")
        if self._trochlea_variant() == "none":
            self._on_sulcus_pin_changed()
            return ("Trochlea guide: inactive - choose 'MaMaMia pin' or 'PGR cut' under 'Trochlea'.")
        self._trochlea_gizmo()
        self._on_sulcus_pin_changed()
        return ("Trochlea guide (" + self._trochlea_variant_text() + "), on the femur as it is - no osteotomy: "
                "1. place the pin / cut plane with the gizmo, 2. paint the footprint on the trochlea, "
                "3. 'Extrude guide'.")

    def _on_trochlea_variant_changed(self):
        if not self._guide_mode_is_trochlea():
            if getattr(self, "_guide_mode", "saw") == "saw":        # saw guide: None / MaMaMia pin / PGR cut
                text = self.trochlea_variant.currentText
                button = getattr(self, "sulcus_pin_button", None)
                if text != "None":
                    self._saw_trochlea_choice = text
                if button is not None:
                    if button.checked == (text != "None"):
                        self._on_sulcus_pin_changed()           # MaMaMia <-> PGR: pin / plane / status
                    else:
                        button.setChecked(text != "None")        # gizmo + cut plane on / off
                    self._warn_guides_outdated()
            return
        self._trochlea_choice = self.trochlea_variant.currentText
        if self._trochlea_variant() == "none":
            self._on_sulcus_pin_changed()                     # removes / hides pin and cut plane
            if hasattr(self, "_sync_sulcus_visibility"):
                self._sync_sulcus_visibility()
            self.guide_status.setText(self._trochlea_start_text())
            return
        self._trochlea_gizmo()
        self._on_sulcus_pin_changed()                         # pin + cut plane
        if hasattr(self, "_sync_sulcus_visibility"):
            self._sync_sulcus_visibility()
        self._store_trochlea_plan()
        self._warn_guides_outdated()

    def onTrochleaPins(self):
        """'Fixation pins' / 'Finish pins': click mode for the fixation pins of the trochlea guide."""
        if getattr(self, "_guide_active_tool", None) == "pins":
            self.onGuideToolToggled("pins", False)           # ends the clicking, rebuilds a changed guide
            self.trochlea_pins_button.setText("Fixation pins")
            return
        self.onGuideToolToggled("pins", True)
        if getattr(self, "_guide_active_tool", None) == "pins":
            self.trochlea_pins_button.setText("Finish pins")
            self.guide_status.setText("Fixation pins: click on the bone where a pin should go (click a pin again "
                                      "to remove it) - 2-3 pins outside the resection. Then 'Finish pins'.")

    # --- fixation pins -------------------------------------------------------------------------
    def _trochlea_axis(self):
        """Outward unit axis (bone -> guide) of the trochlea pin; the fixation pins run parallel to it."""
        gizmo = self._trochlea_gizmo(create=False)
        if gizmo is not None:
            frame, error = self._sulcus_frame(self._sulcus_side())
            _origin, z = self._sulcus_axes(gizmo)
            if not error:
                c = frame[0]
                z = z - float(np.dot(z, c)) * c
                if float(np.dot(z, frame[2])) < 0.0:
                    z = -z
            return guide_logic.unit(z)
        frame, error = self._sulcus_frame(self._sulcus_side())
        return None if error else guide_logic.unit(frame[2])

    def _trochlea_pin_diameter(self):
        chosen = self.guide_pin.currentText
        if not chosen.startswith("Auto"):
            return float(chosen.split()[0])
        width = self._get_condyle_width(self._sulcus_side().lower(), self.SULCUS_BONE)
        return guide_logic.auto_pin_diameter(width)

    def _trochlea_pgr_plane(self, gap):
        """(origin, unit normal, disc radius) of the PGR cut plane, or None."""
        pin = self._sulcus_pin_plan(gap)
        if pin is None:
            return None
        a = guide_logic.unit(np.asarray(pin["axis"], float))
        origin = np.asarray(pin["entry"], float) - float(self.sulcus_depth.value) * a
        return origin, a, self._sulcus_disc_radius(self._sulcus_side())

    def _toggle_trochlea_pin(self, hit):
        node = slicer.mrmlScene.GetFirstNodeByName(self.GUIDE_PINS_NAME)
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", self.GUIDE_PINS_NAME)
            node.CreateDefaultDisplayNodes()
            node.SetLocked(True)
            node.GetDisplayNode().SetSelectedColor(0.95, 0.95, 0.3)
            node.GetDisplayNode().SetGlyphScale(1.5)
            node.GetDisplayNode().SetTextScale(2.5)
        p = np.asarray(hit, float)
        for i in range(node.GetNumberOfControlPoints()):
            if np.linalg.norm(np.array(node.GetNthControlPointPositionWorld(i)) - p) < 2.0:
                node.RemoveNthControlPoint(i)
                self._relabel_pins(node)
                self._pins_dirty = True
                self.guide_status.setText(f"Fixation pin removed ({node.GetNumberOfControlPoints()} set).")
                return
        axis = self._trochlea_axis()
        if axis is None:
            self._pin_feedback("No pin: the femur landmarks for the pin axis are missing.", p, ok=False)
            return
        gap = float(self.guide_gap.value)
        plane = self._trochlea_pgr_plane(gap) if self._trochlea_variant() == "pgr" else None
        if plane is not None and self._trochlea_pin_crosses_cut(p, axis, plane):
            self._pin_feedback("No pin there: it would run through the PGR resection - set it outside the "
                               "cut (proximal on the shaft or on the condyles beside it).", p, ok=False)
            return
        index = node.AddControlPointWorld(vtk.vtkVector3d(*p))
        node.SetNthControlPointDescription(index, "trochlea")
        self._relabel_pins(node)
        self._pins_dirty = True
        self._pin_feedback(None, p, ok=True)
        self.guide_status.setText(f"Fixation pin {node.GetNthControlPointLabel(index)} set; "
                                  f"{node.GetNumberOfControlPoints()} set. Set 2-3, then 'Finish pins'.")

    def _trochlea_pin_crosses_cut(self, point, axis, plane):
        """True if a pin through `point` along `axis` meets the PGR cut plane inside the resected disc."""
        origin, normal, radius = plane
        a = guide_logic.unit(np.asarray(axis, float))
        denom = float(np.dot(a, normal))
        if abs(denom) < 1e-6:
            return False
        t = float(np.dot(origin - np.asarray(point, float), normal)) / denom
        hit = np.asarray(point, float) + t * a
        rel = hit - origin
        rel = rel - float(np.dot(rel, normal)) * normal
        return float(np.linalg.norm(rel)) < radius + 1.0

    def _plan_trochlea_pins(self, mesh, gap):
        """Fixation pins (+ the MaMaMia sleeve) of the trochlea guide -> (pins, note)."""
        axis = self._trochlea_axis()
        if axis is None:
            return [], "WARNING: no pin axis - the femur landmarks are missing."
        bone = self._sulcus_bone(self._sulcus_side())
        obb = self._pin_obb_tree(bone if bone is not None else mesh)
        diameter = self._trochlea_pin_diameter()
        node = slicer.mrmlScene.GetFirstNodeByName(self.GUIDE_PINS_NAME)
        plane = self._trochlea_pgr_plane(gap) if self._trochlea_variant() == "pgr" else None
        pins, rejected, crossing = [], [], []
        for i in range(node.GetNumberOfControlPoints() if node is not None else 0):
            p = np.array(node.GetNthControlPointPositionWorld(i))
            label = node.GetNthControlPointLabel(i)
            pin = guide_logic.plan_pin(obb, p, axis, diameter, gap)
            if "error" in pin:
                rejected.append(f"{label}: {pin['error']}")
                continue
            pin["label"], pin["segment"] = label, "trochlea"
            if plane is not None and self._trochlea_pin_crosses_cut(pin["entry"], axis, plane):
                crossing.append(label)
            pins.append(pin)
            mark = pin["top"] + 0.3 * pin["axis"]
            node.SetNthControlPointPositionWorld(i, float(mark[0]), float(mark[1]), float(mark[2]))
        capped = guide_logic.cap_pin_lengths(pins) if len(pins) > 1 else []
        lengths = [p["bone_length"] for p in pins]
        note = "" if not pins else (f"{len(pins)} fixation pin(s) Ø {diameter:.1f} mm, parallel to the trochlea pin axis"
                + (f", in bone {min(lengths):.1f}-{max(lengths):.1f} mm" if lengths else "") + ".")
        if crossing:
            note += ("\nWARNING: fixation pin(s) " + ", ".join(crossing) + " run through the PGR resection - "
                     "move them outside the cut.")
        if capped:
            note += "\nShortened (would run on into another bone): " + ", ".join(str(c) for c in capped) + "."
        if rejected:
            note += "\nNot built: " + "; ".join(rejected)
        if self._trochlea_variant() == "mamamia":
            sulcus = self._sulcus_pin_plan(gap)
            if sulcus is None:
                note += "\nWARNING: MaMaMia pin missing - move its gizmo onto the trochlea."
            else:
                pins = list(pins) + [sulcus]
                note += (f"\nMaMaMia pin Ø {sulcus['diameter']:.1f} mm: sleeve built in, "
                         f"{sulcus['bone_length']:.1f} mm in bone.")
        self._store_trochlea_plan()
        return pins, note.strip()

    def _store_trochlea_plan(self):
        """Variant, pin size and cut depth on the gizmo - part of the guide's plan fingerprint."""
        gizmo = self._trochlea_gizmo(create=False)
        if gizmo is not None:
            gizmo.SetAttribute("Doggybone.TrochleaPlan", f"{self._trochlea_variant()}|{self.guide_sulcus_pin.currentText}"
                                                         f"|{float(self.sulcus_depth.value):.2f}")

    # --- PGR saw slot --------------------------------------------------------------------------
    def _plan_trochlea_slot(self, gap):
        """PGR: one saw slot in the cut plane of the trochlea -> (slots, notes, pin text)."""
        if self._trochlea_variant() != "pgr":
            return [], [], ""
        plane = self._trochlea_pgr_plane(gap)
        if plane is None:
            return [], ["WARNING: PGR - the pin axis misses the femur, move the gizmo onto the trochlea"], ""
        origin, normal, radius = plane
        side = self._sulcus_side()
        frame, error = self._sulcus_frame(side)
        if error:
            return [], [f"WARNING: PGR - {error}"], ""
        bone = self._sulcus_bone(side)
        from vtk.util.numpy_support import vtk_to_numpy
        bone_points = vtk_to_numpy(bone.GetPoints().GetData()).astype(float)

        def in_disc(points):
            rel = points - origin
            rel = rel - np.outer(rel @ normal, normal)
            return np.linalg.norm(rel, axis=1) <= radius
        # the section of the whole femur may run on along the shaft: only the resected trochlear disc counts
        contour = guide_logic.section_contour(bone, origin, normal, search_radius=radius + 10.0)
        if contour is not None:
            contour = contour[in_disc(contour)]
            if len(contour) < 3:
                contour = None
        v_hint = -np.asarray(frame[0], float)        # condylar axis medial -> lateral: saw from medial
        slot = guide_logic.plan_slot(bone_points[in_disc(bone_points)], contour, origin, normal, None, v_hint, gap,
                                     adjust=self._saw_box_adjustment("trochlea"))
        if "error" in slot:
            return [], [f"WARNING: PGR slot - {slot['error']}"], ""
        slot["label"] = "trochlea"
        return [slot], [f"PGR saw slot {slot['length']:.1f} mm long in the cut plane "
                        f"{float(self.sulcus_depth.value):.2f} mm below the pin entry (resection Ø "
                        f"{2.0 * radius:.0f} mm), saw from medial - turn the green box gizmo for another side"], ""
