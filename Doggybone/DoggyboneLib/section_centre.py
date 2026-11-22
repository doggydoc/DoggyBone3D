# DoggyBone3D - canine osteotomy planning and patient-specific cutting guides for 3D Slicer
# Copyright (c) 2026 Matthias Frank, Kleintierklinik Frank & Partner, Freiburg, Germany
# Licensed under the MIT License, see LICENSE in the repository root.

"""Centre of a long bone's diaphysis as the AREA CENTROID of its cross-section.

The section plane is perpendicular to the LOCAL bone axis; that axis is refined iteratively from the
centroids of two neighbouring sections, so an oblique first guess does not bias the result. The
filled OUTER contour is used (medullary cavity included), so a thin or incomplete cortex hardly
matters, and neighbouring bones in the same plane (fibula, patella, fabellae) are left out: only the
contour that contains the picked point - or lies nearest to it - counts.
"""

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _frame(n):
    n = _unit(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(n, helper))
    return e1, np.cross(n, e1)


def _section_segments(polydata, point, normal):
    """Line segments (M x 2 x 3) where the plane (point, normal) cuts the surface."""
    plane = vtk.vtkPlane()
    plane.SetOrigin(*[float(v) for v in point])
    plane.SetNormal(*[float(v) for v in normal])
    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(polydata)
    cutter.Update()
    out = cutter.GetOutput()
    if out is None or out.GetNumberOfPoints() < 2 or out.GetNumberOfLines() == 0:
        return None
    P = vtk_to_numpy(out.GetPoints().GetData()).astype(float)
    legacy = vtk.vtkIdTypeArray()
    out.GetLines().ExportLegacyFormat(legacy)            # GetData() is deprecated since VTK 9.6
    lines = vtk_to_numpy(legacy)
    # cutter output: [2, i, j, 2, i, j, ...]
    if len(lines) % 3 == 0 and np.all(lines[0::3] == 2):
        pairs = np.stack([lines[1::3], lines[2::3]], axis=1)
    else:
        pairs, k = [], 0
        while k < len(lines):
            m = int(lines[k])
            ids = lines[k + 1:k + 1 + m]
            pairs += [(ids[j], ids[j + 1]) for j in range(m - 1)]
            k += m + 1
        pairs = np.asarray(pairs, int)
    return P[pairs]


def section_centre(polydata, point, normal, reach=40.0, res=0.1, max_distance=6.0, outline=None):
    """(centre 3D, area mm^2) of the bone cross-section in the plane (point, normal), or (None, 0).
    The section is rasterised (res mm pixels): everything enclosed by the cut outline is filled -
    the medullary canal too - and the filled region that contains `point` (or, for a point picked
    on the surface, the region nearest to it, at most 6 mm away) gives the area centroid.
    Robust against small gaps in the outline."""
    from scipy import ndimage as ndi
    n = _unit(normal)
    origin = np.asarray(point, float)
    seg = _section_segments(polydata, origin, n)
    if seg is None:
        return None, 0.0
    e1, e2 = _frame(n)
    xy = np.stack([(seg - origin) @ e1, (seg - origin) @ e2], axis=-1)        # (M, 2, 2)
    keep = np.all(np.abs(xy) <= reach, axis=(1, 2))
    xy = xy[keep]
    if len(xy) == 0:
        return None, 0.0
    lo = xy.reshape(-1, 2).min(axis=0) - 1.0
    hi = xy.reshape(-1, 2).max(axis=0) + 1.0
    lo = np.minimum(lo, -1.0)
    hi = np.maximum(hi, 1.0)
    shape = tuple(int(np.ceil((hi[k] - lo[k]) / res)) + 1 for k in range(2))
    wall = np.zeros(shape, dtype=bool)
    lengths = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1)
    steps = np.maximum(2, np.ceil(lengths / (0.5 * res)).astype(int) + 1)
    for count in np.unique(steps):
        sel = steps == count
        t = np.linspace(0.0, 1.0, int(count))[None, :, None]
        pts = xy[sel, 0][:, None, :] + t * (xy[sel, 1] - xy[sel, 0])[:, None, :]
        idx = np.rint((pts.reshape(-1, 2) - lo) / res).astype(int)
        wall[idx[:, 0], idx[:, 1]] = True
    wall = ndi.binary_dilation(wall)                       # close sub-pixel gaps of the outline
    free, _n = ndi.label(~wall)
    border = set(np.unique(np.concatenate([free[0, :], free[-1, :], free[:, 0], free[:, -1]]))) - {0}
    outside = np.isin(free, list(border))
    filled = ~outside                                      # outline + everything it encloses
    regions, count = ndi.label(filled)
    if count == 0:
        return None, 0.0
    q = np.rint((np.zeros(2) - lo) / res).astype(int)
    label = int(regions[q[0], q[1]]) if (0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]) else 0
    if label == 0:
        dist, (ia, ib) = ndi.distance_transform_edt(regions == 0, return_indices=True)
        if dist[q[0], q[1]] * res > max_distance:
            return None, 0.0                               # no bone near the picked point in this plane
        label = int(regions[ia[q[0], q[1]], ib[q[0], q[1]]])
    if outline is not None:                                # the outer contour of that region, for display
        outline.append(_region_outline(regions == label, lo, res, origin, e1, e2))
    region = regions == label
    ii, jj = np.nonzero(region)
    # the dilated outline is ~3 pixels wide, centred on the contour: its outer half lies OUTSIDE the
    # bone - counted half, the area is not overestimated (by ~5 % at r = 6 mm); the centroid keeps
    # all pixels (the band is symmetric about the contour)
    outer_wall = region & wall & ndi.binary_dilation(outside, iterations=3)
    area = (len(ii) - 0.5 * float(outer_wall.sum())) * res * res
    cx = lo[0] + float(ii.mean()) * res
    cy = lo[1] + float(jj.mean()) * res
    return origin + cx * e1 + cy * e2, area


def _region_outline(mask, lo, res, origin, e1, e2):
    """Outer contour (vtkPolyData lines, 3D) of a filled 2D pixel region."""
    nx, ny = mask.shape
    image = vtk.vtkImageData()
    image.SetDimensions(nx, ny, 1)
    image.SetOrigin(float(lo[0]), float(lo[1]), 0.0)
    image.SetSpacing(res, res, 1.0)
    from vtk.util.numpy_support import numpy_to_vtk
    image.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(mask.astype(np.float32).ravel(order="F")),
                                                 deep=True, array_type=vtk.VTK_FLOAT))
    squares = vtk.vtkMarchingSquares()
    squares.SetInputData(image)
    squares.SetValue(0, 0.5)
    squares.Update()
    lines = squares.GetOutput()
    if lines.GetNumberOfPoints() == 0:
        return None
    xy = vtk_to_numpy(lines.GetPoints().GetData()).astype(float)
    world = np.asarray(origin, float) + xy[:, 0:1] * e1 + xy[:, 1:2] * e2
    points = vtk.vtkPoints()
    from vtk.util.numpy_support import numpy_to_vtk as _n2v
    points.SetData(_n2v(np.ascontiguousarray(world), deep=True))
    out = vtk.vtkPolyData()
    out.SetPoints(points)
    out.SetLines(lines.GetLines())
    return out


def crop(polydata, centre, radius=50.0):
    """Only the surface within `radius` mm of centre - the sections are cut much faster on it."""
    sphere = vtk.vtkSphere()
    sphere.SetCenter(*[float(v) for v in centre])
    sphere.SetRadius(float(radius))
    extract = vtk.vtkExtractPolyDataGeometry()
    extract.SetInputData(polydata)
    extract.SetImplicitFunction(sphere)
    extract.ExtractInsideOn()
    extract.ExtractBoundaryCellsOn()
    extract.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(extract.GetOutput())
    return out if out.GetNumberOfPoints() > 0 else polydata


def _point_normals(polydata):
    """Per-point normals (N x 3) of the surface - its own, or computed - or None."""
    normals = polydata.GetPointData().GetNormals()
    if normals is None or normals.GetNumberOfTuples() != polydata.GetNumberOfPoints():
        f = vtk.vtkPolyDataNormals()
        f.SetInputData(polydata)
        f.SplittingOff()                                   # keeps the point ids
        f.ComputePointNormalsOn()
        f.ComputeCellNormalsOff()
        f.Update()
        out = f.GetOutput()
        normals = out.GetPointData().GetNormals()
        if normals is None or out.GetNumberOfPoints() != polydata.GetNumberOfPoints():
            return None
    return vtk_to_numpy(normals).astype(float)


def local_axis(polydata, point, radius=15.0):
    """Rough local bone axis from the surface points within `radius` of point (widened up to 3x if
    there are too few): the direction the surface NORMALS are perpendicular to (the eigenvector of the
    smallest eigenvalue of their scatter matrix - a tube's axis, however thick the bone: the main
    direction of the points themselves turns transverse once the patch is wider than long). Without
    normals: the main direction of the points."""
    P = vtk_to_numpy(polydata.GetPoints().GetData()).astype(float)
    distance = np.linalg.norm(P - np.asarray(point, float), axis=1)
    for r in (radius, 2.0 * radius, 3.0 * radius):
        sel = distance <= r
        if sel.sum() >= 20:
            break
    else:
        return None
    N = _point_normals(polydata)
    if N is not None:
        n = N[sel]
        n = n[np.linalg.norm(n, axis=1) > 1e-9]
        if len(n) >= 20:
            _w, v = np.linalg.eigh(n.T @ n)
            return _unit(v[:, 0])
    near = P[sel]
    centred = near - near.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    return _unit(vt[0])


def diaphysis_centre(polydata, point, axis_hint=None, step=5.0, iterations=4, max_distance=6.0, outline=None):
    """(centre, axis, area) of the diaphysis at the height of `point`: area centroid of the section
    perpendicular to the local bone axis, the axis refined from the centroids at +-step mm.
    Returns (None, None, 0) if there is no bone there."""
    p = np.asarray(point, float)
    polydata = crop(polydata, p, 50.0)                    # cut only the bone around the point (fast)
    a = _unit(axis_hint) if axis_hint is not None else local_axis(polydata, p)
    if a is None:
        return None, None, 0.0
    for _k in range(iterations):
        c0, _area = section_centre(polydata, p, a, max_distance=max_distance)
        if c0 is None:
            return None, None, 0.0
        cp, _ = section_centre(polydata, c0 + step * a, a)
        cm, _ = section_centre(polydata, c0 - step * a, a)
        if cp is None or cm is None:
            break
        a_new = _unit(cp - cm)
        if float(np.dot(a_new, a)) < 0.0:
            a_new = -a_new
        change = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(a_new, a)))))))
        a = a_new
        if change < 0.2:
            break
    centre, area = section_centre(polydata, p, a, max_distance=max_distance,   # plane through the picked HEIGHT
                                  outline=outline)
    if centre is None:
        return None, None, 0.0
    return centre, a, area
