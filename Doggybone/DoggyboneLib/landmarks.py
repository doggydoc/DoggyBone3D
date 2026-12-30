# DoggyBone3D - canine osteotomy planning and patient-specific cutting guides for 3D Slicer
# Copyright (c) 2026 Matthias Frank, Kleintierklinik Frank & Partner, Freiburg, Germany
# Based on BoneAngleMeter, Copyright (c) 2022 Juliette Burg Personnaz, Andreas Voigt
# (CTK, LMU Munich) - https://github.com/jburgp/BoneAngleMeter_public
# Licensed under the MIT License, see LICENSE in the repository root.

from DoggyboneLib.landmark_logic import SimpleLandmark, SphereLandmark, CentroidLandmark, AxisLandmark

# first guess of the bone axis for the diaphysis centres (proximal names, distal names)
TIBIA_AXIS = (("intercondylar eminence",), ("Talus centre",))
FEMUR_AXIS = (("femur head",), ("medial femur condyle", "lateral femur condyle"))

LANDMARKS = [
    CentroidLandmark('distal tibia midpoint',
                     "Click on the distal tibial diaphysis at the most distal level where the cross-section is still "
                     "round. Only the height of the click counts: the point is set to the area centroid of the bone "
                     "cross-section at that level (perpendicular to the local bone axis, medullary canal included).",
                     r"Resources/descriptions/disttibiamiddpoint.png", axis_from=TIBIA_AXIS),
    CentroidLandmark('proximal tibia midpoint',
                     "Click on the tibial diaphysis at the level of the nutrient foramen. Only the height of the "
                     "click counts: the point is set to the area centroid of the bone cross-section at that level "
                     "(perpendicular to the local bone axis, medullary canal included).",
                     r"Resources/descriptions/proxtibiamidpoint.png", axis_from=TIBIA_AXIS),
    SimpleLandmark('lateral cochlea',
                   "Choose the most cranial point of the lateral cochlea tibiae (distal reference axis of the "
                   "tibial torsion).",
                   r"Resources/descriptions/lateralcochlea.png"),
    SimpleLandmark('medial cochlea',
                   "Choose the most cranial point of the medial cochlea tibiae (distal reference axis of the tibial "
                   "torsion).",
                   r"Resources/descriptions/medialcochlea.png"),
    SimpleLandmark('condylus medialis tibiae',
                   "Choose the most caudal point on the convex surface of the medial tibial condyle (proximal "
                   "reference axis for torsion and rotation; with the TPA it fixes the sagittal plane).",
                   r"Resources/descriptions/condylusmedtibiae.png"),
    SimpleLandmark('condylus lateralis tibiae',
                   "Choose the most caudal point on the convex surface of the lateral tibial condyle (proximal "
                   "reference axis for torsion and rotation; with the TPA it fixes the sagittal plane).",
                   r"Resources/descriptions/condyluslateralistibiae.png"),
    SimpleLandmark('lateral condyle articulation point tibia',
                   "Choose the lowest point in the middle of the articular groove of the lateral tibial condyle "
                   "(proximal joint line, aMPTA).",
                   r"Resources/descriptions/latcondylearticulationpoint.png"),
    SimpleLandmark('medial condyle articulation point tibia',
                   "Choose the lowest point in the middle of the articular groove of the medial tibial condyle "
                   "(proximal joint line, aMPTA).",
                   r"Resources/descriptions/medialcondylearticulationpoint.png"),
    SimpleLandmark('medial cochlea articulation point tibia',
                   "Choose the lowest point in the middle of the articular groove of the medial cochlea (distal "
                   "joint line, aMDTA).",
                   r"Resources/descriptions/medcochleaarticulationpoint.png"),
    SimpleLandmark('lateral cochlea articulation point tibia',
                   "Choose the lowest point in the middle of the articular groove of the lateral cochlea (distal "
                   "joint line, aMDTA).",
                   r"Resources/descriptions/lateralcochleaarticulationpoint.png"),
    SimpleLandmark('medial talus',
                   "Choose the most dorsal point on the trochlea tali.",
                   r"Resources/descriptions/medialtalus.png"),
    SimpleLandmark('lateral talus',
                   "Choose the most dorsal point on the trochlea tali.",
                   r"Resources/descriptions/lateraltalus.png"),
    SimpleLandmark('intercondylar eminence',
                   "Choose the centre between the medial and lateral intercondylar tubercles - proximal end of the "
                   "mechanical (functional) axis used for the TPA.",
                   r""),
    SimpleLandmark('cranial medial tibial plateau',
                   "Choose the most cranial point of the articular surface of the medial tibial condyle - the line "
                   "to the caudal point is the plateau line of the TPA.",
                   r""),
    SimpleLandmark('caudal medial tibial plateau',
                   "Choose the most caudal point of the articular surface of the medial tibial condyle - the line "
                   "to the cranial point is the plateau line of the TPA.",
                   r""),
    SimpleLandmark('Talus centre',
                   "Choose the centre of the talus (trochlea tali), checked in the frontal and the sagittal view - "
                   "distal end of the mechanical (functional) axis.",
                   r"Resources/descriptions/taluscentre.png"),
    SimpleLandmark('Metatarsal centre',
                   "Choose the center of the metatarsal bone, at the level used for the distal reference point of the tibio-metatarsal rotation.",
                   r"Resources/descriptions/metatarsalcentre.png"),
    SphereLandmark('medial femur condyle',
                   "Place the center inside the medial condyle, then adjust the sphere's radius until it best matches the condyle surface.",
                   r"Resources/descriptions/medfemurcondyle.png"),
    SphereLandmark('lateral femur condyle',
                   "Place the center inside the lateral condyle, then adjust the sphere's radius until it best matches the condyle surface.",
                   r"Resources/descriptions/lateralfemurcondyle.png"),
    CentroidLandmark('Femur midpoint 33%',
                     "Midpoint of the femoral diaphysis at 33 % of the femoral length from proximal. Set "
                     "AUTOMATICALLY from the femoral head and condyle spheres (and again when these change), centred "
                     "in the cross-section - no click needed.",
                     r"Resources/descriptions/proxfemurmidpoint.png", axis_from=FEMUR_AXIS, fraction=0.33),
    CentroidLandmark('Femur midpoint 50%',
                     "Midpoint of the femoral diaphysis at 50 % of the femoral length (mid-femur). Set "
                     "AUTOMATICALLY from the femoral head and condyle spheres (and again when these change), centred "
                     "in the cross-section - no click needed.",
                     r"Resources/descriptions/distfemurmidpoint.png", axis_from=FEMUR_AXIS, fraction=0.50),
    SimpleLandmark('Femur distal metaphysis',
                   "OPTIONAL - set by hand in the centre of the distal metaphysis, just proximal of the trochlear "
                   "groove; check it in two slice views. Used for the frontal CORA (blue plane, 'Varus/Valgus "
                   "(CORA)') and the sagittal CORA (orange plane, 'Pro/Recurvatum (CORA)').",
                   r""),
    AxisLandmark('Femur frontal plane point',
                 "OPTIONAL - appears where the blue plane meets the condylar axis. Drag it medially / laterally: "
                 "it stays on the condylar axis and moves the blue plane and the frontal CORA with it. Delete it "
                 "to return the plane to the metaphysis point.",
                 r"", line_from=("medial femur condyle", "lateral femur condyle")),
    SimpleLandmark('femoral neck base',
                   "Second point of the femoral neck axis (from the head centre): in the MIDDLE OF THE TROCHANTERIC "
                   "(INTERTROCHANTERIC) FOSSA, on the bone, directly proximal of the neck base centre (the centre of "
                   "the proximal metaphysis at the height of the highest elevation of the lesser trochanter). Note: "
                   "the published neck base centre (Bruehschwein et al. 2022) is that metaphysis centre itself - "
                   "antetorsion values are not directly comparable with it.",
                   r"Resources/descriptions/femurneck.png"),
    SphereLandmark('femur head',
                   "Place the center inside the femoral head, then adjust the sphere's radius until it best matches the articular surface.",
                   r"Resources/descriptions/point on femur head.png")
]

# Earlier names of landmarks -> current name. Saved scenes and exported landmark files that still use
# an old name are recognised (see DoggyboneWidget._relink_existing_landmarks and the CSV import).
LEGACY_LANDMARK_NAMES = {"Femur midpoint 30%": "Femur midpoint 33%", "femur neck": "femoral neck base"}


def current_landmark_name(name):
    return LEGACY_LANDMARK_NAMES.get(name, name)

