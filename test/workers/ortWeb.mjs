/**
 * ortWeb.mjs — onnxruntime-web's calls as js/ortModels.js makes them, on onnxruntime-node: what js/paintWorker.js
 * imports when it runs headless (test/workers/nodeWorker.mjs). A session takes a file: URL (the harness's model
 * URLs) or a path; the browser's wasm settings (env.wasm) have nothing to set here.
 */
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const ort = createRequire(import.meta.url)('onnxruntime-node');

export const env = { wasm: {} };
export const Tensor = ort.Tensor;
export const InferenceSession = {
  create: (url) => ort.InferenceSession.create(String(url).startsWith('file:') ? fileURLToPath(url) : url,
    { intraOpNumThreads: 2, interOpNumThreads: 1 }),
};
