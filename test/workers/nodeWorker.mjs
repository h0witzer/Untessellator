/**
 * nodeWorker.mjs — one of the studio's module workers (js/knit/worker.js, js/paintWorker.js) run unchanged in a Node
 * worker thread, so the headless harness (test/studioExport.mjs) runs the code the page runs. workerData.module is
 * the worker's file URL. What a browser module worker has and a Node thread lacks:
 *   self          postMessage and onmessage on the thread's port (a handler gets {data}, as in a browser)
 *   onnxruntime   js/paintWorker.js imports onnxruntime-web by URL (ortModels.ORT_URL): resolved to ortWeb.mjs, the
 *                 same calls on onnxruntime-node
 *   fetch file:   the model sidecars (ortModels) are fetched beside each model, and the harness's model URLs are
 *                 file: URLs, which Node's fetch does not read
 * workerData.kernel ('own', our engine, or 'occt'): the engine loads before the worker takes its first message, as the studio's warm export
 * worker has it (studio.js warmKernel). {type: 'warm'} is posted once the worker is ready.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { registerHooks } from 'node:module';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const ORT_WEB = /^https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@/;
registerHooks({
  resolve(specifier, context, next) {
    if (ORT_WEB.test(specifier)) return { url: new URL('./ortWeb.mjs', import.meta.url).href, shortCircuit: true };
    return next(specifier, context);
  },
});

const webFetch = globalThis.fetch;
globalThis.fetch = async (input, init) => {
  const url = String(input instanceof Request ? input.url : input);
  if (!url.startsWith('file:')) return webFetch(input, init);
  try { return new Response(await readFile(fileURLToPath(url))); } catch { return new Response(null, { status: 404 }); }
};

let handler = null;
globalThis.self = {
  postMessage: (data, transfer) => parentPort.postMessage(data, transfer),
  get onmessage() { return handler; },
  set onmessage(fn) { handler = fn; },
};
parentPort.on('message', (data) => handler?.({ data }));

if (workerData.kernel === 'occt') await (await import('../../js/knit/occt.js')).loadOcct();
else if (workerData.kernel) await (await import('../../js/knit/own/index.js')).loadOwn();
await import(workerData.module);
parentPort.postMessage({ type: 'warm' });
