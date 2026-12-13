/**
 * knit/occt.js — OpenCASCADE for the knitter: opencascade.js 2.0 (OCCT 7.6-era, the "full" build), in
 * the browser from a CDN and in Node from node_modules, so the harnesses run what the studio runs.
 *
 * 1.1.4, the build the old exporter loads, binds neither GeomAPI_Interpolate nor
 * TopTools_IndexedDataMapOfShapeListOfShape, which the knitter needs; 2.0's full build has both
 * (TColgp_HArray1OfPnt still has no binding, so knit/geometry.js interpolates the B-splines itself).
 */

import { loadSsi } from './ssi.js';
import { loadBrep } from './brep.js';

export const OCCT_VERSION = '2.0.0-beta.b5ff984';
const CDN = `https://unpkg.com/opencascade.js@${OCCT_VERSION}/dist/`;
const isNode = typeof process !== 'undefined' && !!process.versions?.node && typeof window === 'undefined'
  && typeof importScripts === 'undefined';

let loading = null;

/** The OCCT module, loaded once. */
export function loadOcct({ onStatus } = {}) {
  if (!loading) {
    loading = (async () => {
      // ssi (exact edges, knit/ssi.js) and our checker (the face path's judge, knit/brep.js) load beside the kernel;
      // without ssi the knitter builds its edges as before, without the checker the kernel judges the face path
      await Promise.all([loadSsi().catch(() => null), loadBrep().catch(() => null)]);
      if (isNode) {
        const { default: init } = await import('opencascade.js/dist/node.js');
        return init();
      }
      onStatus?.('Downloading the geometry kernel (about 50 MB, cached after the first time)…');
      const { default: factory } = await import(/* @vite-ignore */ `${CDN}opencascade.full.js`);
      onStatus?.('Starting the geometry kernel…');
      return new factory({ locateFile: (p) => (p.endsWith('.wasm') ? `${CDN}opencascade.full.wasm` : p) });
    })();
    loading.catch(() => { loading = null; });
  }
  return loading;
}

/**
 * A readable message for an error out of the kernel. OCCT's exceptions reach JavaScript as pointers (a bare number such
 * as 24), which opencascade.js decodes into the exception's class and message; a RangeError from inside the kernel is
 * its stack overflowing.
 */
export function kernelError(oc, err) {
  if (err instanceof RangeError) return 'kernel stack overflow';
  if (typeof err === 'number' && oc?.OCJS?.getStandard_FailureData) {
    try {
      const failure = oc.OCJS.getStandard_FailureData(err);
      const name = failure.DynamicType().get().Name();
      const message = failure.GetMessageString();
      return message ? `${name}: ${message}` : name;
    } catch { /* not a Standard_Failure */ }
  }
  return String(err?.message ?? err);
}

/**
 * STEP AP214 text for a shape. names: one per solid of `shape` (in its order): the file is then one product, `part`,
 * with each solid a MANIFOLD_SOLID_BREP of that name (XCAF sub-shape names, which CAD programs show as body names).
 * Without names, the plain writer, as before.
 */
export function writeStep(oc, shape, { names = null, part = 'Part' } = {}) {
  if (oc?.own) return oc.own.writeStep(oc, shape, { names, part });
  if (names) return writeNamed(oc, shape, names, part);
  const writer = new oc.STEPControl_Writer_1();
  const st = writer.Transfer(shape, oc.STEPControl_StepModelType.STEPControl_AsIs, true, new oc.Message_ProgressRange_1());
  if (st !== oc.IFSelect_ReturnStatus.IFSelect_RetDone) throw new Error('STEP transfer failed');
  const path = `/tmp/knit-${Date.now()}.step`;
  if (writer.Write(path) !== oc.IFSelect_ReturnStatus.IFSelect_RetDone) throw new Error('STEP write failed');
  const text = oc.FS.readFile(path, { encoding: 'utf8' });
  try { oc.FS.unlink(path); } catch { /* the file is in memory; nothing to clean */ }
  writer.delete();
  return text;
}

function writeNamed(oc, shape, names, part) {
  const solids = [];
  for (const ex = new oc.TopExp_Explorer_2(shape, oc.TopAbs_ShapeEnum.TopAbs_SOLID, oc.TopAbs_ShapeEnum.TopAbs_SHAPE); ex.More(); ex.Next()) solids.push(ex.Current());
  // the sub-shape names are written only when this is set before the document and the writer exist
  oc.STEPCAFControl_Controller.Init();
  oc.Interface_Static.SetIVal('write.stepcaf.subshapes.name', 1);
  const doc = new oc.Handle_TDocStd_Document_2(new oc.TDocStd_Document(new oc.TCollection_ExtendedString_1()));
  const tool = oc.XCAFDoc_DocumentTool.ShapeTool(doc.get().Main()).get();
  const top = tool.AddShape(shape, false, false);
  oc.TDataStd_Name.Set_1(top, new oc.TCollection_ExtendedString_2(part, true));
  solids.forEach((s, i) => {
    const label = tool.AddSubShape_1(top, s);
    if (!label.IsNull()) oc.TDataStd_Name.Set_1(label, new oc.TCollection_ExtendedString_2(names[i] ?? `Body ${i + 1}`, true));
  });
  const writer = new oc.STEPCAFControl_Writer_1();
  writer.SetNameMode(true);
  // multi null: one file (an empty string writes each product to a file of its own)
  if (!writer.Transfer_1(doc, oc.STEPControl_StepModelType.STEPControl_AsIs, null, new oc.Message_ProgressRange_1())) throw new Error('STEP transfer failed');
  const path = `/tmp/knit-${Date.now()}.step`;
  if (writer.Write(path) !== oc.IFSelect_ReturnStatus.IFSelect_RetDone) throw new Error('STEP write failed');
  const text = oc.FS.readFile(path, { encoding: 'utf8' });
  try { oc.FS.unlink(path); } catch { /* the file is in memory; nothing to clean */ }
  writer.delete();
  try { doc.get().Close(); } catch { /* not bound in every build */ }
  return text;
}

/** A shape as OCCT BRep text: how the export worker posts each finished body (knitSolid's onBody). */
export function brepText(oc, shape) {
  if (oc?.own) return oc.own.brepText(oc, shape);
  const path = `/tmp/body-${Date.now()}-${Math.random().toString(36).slice(2)}.brep`;
  oc.BRepTools.Write_3(shape, path, new oc.Message_ProgressRange_1());
  const text = oc.FS.readFile(path, { encoding: 'utf8' });
  try { oc.FS.unlink(path); } catch { /* the file is in memory; nothing to clean */ }
  return text;
}

/** The shape STEP text holds (one shape for all its roots), as OCCT's reader gives it. */
export function readStep(oc, text) {
  const path = `/tmp/in-${Date.now()}-${Math.random().toString(36).slice(2)}.step`;
  oc.FS.writeFile(path, text);
  const reader = new oc.STEPControl_Reader_1();
  try {
    if (reader.ReadFile(path) !== oc.IFSelect_ReturnStatus.IFSelect_RetDone) return null;
    reader.TransferRoots(new oc.Message_ProgressRange_1());
    return reader.OneShape();
  } finally {
    try { oc.FS.unlink(path); } catch { /* the file is in memory; nothing to clean */ }
    reader.delete();
  }
}

/** The shape BRep text holds (brepText's). */
export function readBrep(oc, text) {
  if (oc?.own) return oc.own.readBrep(oc, text);
  const path = `/tmp/body-${Date.now()}-${Math.random().toString(36).slice(2)}.brep`;
  oc.FS.writeFile(path, text);
  const shape = new oc.TopoDS_Shape();
  oc.BRepTools.Read_2(shape, path, new oc.BRep_Builder(), new oc.Message_ProgressRange_1());
  try { oc.FS.unlink(path); } catch { /* the file is in memory; nothing to clean */ }
  return shape;
}
