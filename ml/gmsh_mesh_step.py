#!/usr/bin/env python3
"""
gmsh_mesh_step.py - mesh a STEP with gmsh, for test/makeThreads.mjs.

WHY: a pass tuned on OCCT's triangulation can read its pattern rather than the surface (ml/mesher_bake.py
measured this for the fill model). gmsh's Frontal-Delaunay mesher, sized from curvature, gives near-isotropic
triangles from a different algorithm. This needs only gmsh (pip install gmsh), not OCP: the caller matches
gmsh's surfaces to its own OCCT faces by centroid and area, as mesher_bake.py does, so surface order is
never relied on.

Usage:  python ml/gmsh_mesh_step.py <in.step> <out.json> [--size-from-curvature 24] [--max-size-share 0.02]
Writes: {"positions": [9 floats per triangle], "tags": [surface tag per triangle],
         "surfaces": [{"tag", "centroid", "area"}]}
"""
import json
import sys


def main(argv):
    args = list(argv)

    def flag(name, default):
        if name in args:
            i = args.index(name)
            value = args[i + 1]
            del args[i:i + 2]
            return float(value)
        return default

    curvature = flag('--size-from-curvature', 24)
    max_share = flag('--max-size-share', 0.02)
    step, out = args
    import gmsh
    gmsh.initialize(['-noenv'])
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.occ.importShapes(step)
    gmsh.model.occ.synchronize()
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
    diag = ((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2) ** 0.5
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', curvature)
    gmsh.option.setNumber('Mesh.MeshSizeMax', max_share * diag)
    gmsh.option.setNumber('Mesh.Algorithm', 6)   # Frontal-Delaunay
    gmsh.model.mesh.generate(2)
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    at = {int(t): (coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]) for i, t in enumerate(node_tags)}
    positions, tags, surfaces = [], [], []
    for _, tag in gmsh.model.getEntities(2):
        mass = gmsh.model.occ.getMass(2, tag)
        cx, cy, cz = gmsh.model.occ.getCenterOfMass(2, tag)
        surfaces.append({'tag': tag, 'centroid': [cx, cy, cz], 'area': mass})
        types, _, nodes = gmsh.model.mesh.getElements(2, tag)
        for kind, n in zip(types, nodes):
            if kind != 2:   # 3-node triangles only
                continue
            for i in range(0, len(n), 3):
                for k in range(3):
                    positions.extend(at[int(n[i + k])])
                tags.append(tag)
    gmsh.finalize()
    with open(out, 'w') as f:
        json.dump({'positions': positions, 'tags': tags, 'surfaces': surfaces}, f)


if __name__ == '__main__':
    main(sys.argv[1:])
