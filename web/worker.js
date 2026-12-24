// Python, NumPy and trained weights run on this device. No user input is sent to a server.
const base = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
async function prepare() {
  importScripts(base + "pyodide.js");
  const py = await loadPyodide({indexURL: base});
  const [bundle] = await Promise.all([
    fetch("./engine.zip").then(r => {
      if (!r.ok) throw new Error("Missing model bundle");
      return r.arrayBuffer();
    }),
    py.loadPackage("numpy")
  ]);
  py.unpackArchive(bundle, "zip");
  py.runPython(`
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools").resolve()))
from reference import Offline
inference = Offline()
def predict(payload):
    return json.dumps(inference(json.loads(payload)), allow_nan=False)
`);
  return py.globals.get("predict");
}
let ready;
self.onmessage = async ({data: {id, body}}) => {
  let predict;
  try {
    ready ??= prepare();
    predict = await ready;
  } catch (error) {
    postMessage({failed: String(error)});
    return;
  }
  try {
    const result = JSON.parse(predict(JSON.stringify(body)));
    postMessage({id, result});
  } catch (error) {
    console.warn(error);
    postMessage({id, error: "Local inference failed. Check the input and retry."});
  }
};
