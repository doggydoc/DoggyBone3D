#-----------------------------------------------------------------------------
set(MODULE_NAME Doggybone)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  DoggyboneLib/__init__.py
  DoggyboneLib/bone_config.py
  DoggyboneLib/bones.py
  DoggyboneLib/bone_export.py
  DoggyboneLib/bone_split.py
  DoggyboneLib/corrected_ct.py
  DoggyboneLib/guide_logic.py
  DoggyboneLib/helpers.py
  DoggyboneLib/landmark_logic.py
  DoggyboneLib/landmarks.py
  DoggyboneLib/laterality.py
  DoggyboneLib/measurement_logic.py
  DoggyboneLib/measurements.py
  DoggyboneLib/osteotomy_logic.py
  DoggyboneLib/section_centre.py
  DoggyboneLib/section_logic.py
  DoggyboneUI/__init__.py
  DoggyboneUI/common.py
  DoggyboneUI/ui_planes.py
  DoggyboneUI/ui_correction.py
  DoggyboneUI/ui_segmentation.py
  DoggyboneUI/ui_guide_edit.py
  DoggyboneUI/ui_guide_build.py
  DoggyboneUI/ui_pins.py
  DoggyboneUI/ui_saw.py
  DoggyboneUI/ui_tibia.py
  DoggyboneUI/ui_limb_bar.py
  DoggyboneUI/ui_combined.py
  DoggyboneUI/ui_report.py
  DoggyboneUI/ui_sulcus.py
  DoggyboneUI/ui_trochlea.py
  DoggyboneUI/ui_centering.py
  DoggyboneUI/ui_condyle_circles.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/Icons/Doggybone_help_logo.png
  Resources/descriptions/condyluslateralistibiae.png
  Resources/descriptions/condylusmedtibiae.png
  Resources/descriptions/distfemurmidpoint.png
  Resources/descriptions/disttibiamiddpoint.png
  Resources/descriptions/femurneck.png
  Resources/descriptions/latcondylearticulationpoint.png
  Resources/descriptions/lateralcochlea.png
  Resources/descriptions/lateralcochleaarticulationpoint.png
  Resources/descriptions/lateralfemurcondyle.png
  Resources/descriptions/lateraltalus.png
  Resources/descriptions/medcochleaarticulationpoint.png
  Resources/descriptions/medfemurcondyle.png
  Resources/descriptions/medialcochlea.png
  Resources/descriptions/medialcondylearticulationpoint.png
  Resources/descriptions/medialtalus.png
  Resources/descriptions/metatarsalcentre.png
  "Resources/descriptions/point on femur head.png"
  Resources/descriptions/proxfemurmidpoint.png
  Resources/descriptions/proxtibiamidpoint.png
  Resources/descriptions/taluscentre.png
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

#-----------------------------------------------------------------------------
if(BUILD_TESTING)
  # Register the DoggyboneTest class in the main script as a ctest (also run by "Reload and Test").
  slicer_add_python_unittest(SCRIPT ${MODULE_NAME}.py)
  add_subdirectory(Testing)
endif()
